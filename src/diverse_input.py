"""训练时的输入多样性变换（DI-FGSM 那一路）。

## 要解决什么

生成器只对着 DINO 和 MAE 训练，可能学到的是「怎么骗这两个 ViT」而不是「怎么破坏
视觉特征」。前者不迁移，后者才迁移。项目里已有两条硬证据说明这件事真的在发生：

    m=784 的损失全程比 m=196 高 0.046   →  愚弄率却高一倍
    40,000 步损失 0.657 → 0.593         →  主线条件 ASR 反而退了 0.93

**损失越低越糟**，这就是过拟合代理模型的定义。

DI 的做法：每步优化前随机改变送进代理模型的图（缩放 / 平移）。扰动必须在多种视角下
同时有效，只对某个特定视角起效的花招活不下来。来源 Xie et al., CVPR 2019；dSVA 自己
的基线 BIA（ICLR 2022）用的随机归一化是同一思路的变体。

## ⚠️ 只在损失路径里用，绝不能进部署

    训练：  z = seed(x) → δ = G(z)·mask → adv = clip(x+δ)   ← 这条链上没有变换
            loss = crit( T(x), T(adv) )                      ← 只有这里有

    部署：  保护和恢复全程不施加 T

所以可逆性完全不受影响：锚点仍原封不动、种子仍能从受保护图读回、误差仍 100% 来自
截断。**老 checkpoint 也不受影响** —— 这纯粹是训练侧的开关，不改变生成器的结构和
权重语义。评估脚本因此不需要读这个参数（与 `--upsample` 不同，那个必须读回）。

## 两个变体，故意设计成对高频的处理相反

| 变体 | 做法 | 对 δ 频谱的影响 |
|---|---|---|
| `resize` | 随机缩小 + 随机位置 padding 回原尺寸 | **削高频**（重采样丢掉新 Nyquist 以上的成分） |
| `shift` | 只随机平移，不改尺度 | **保住频谱**，多样性弱一些 |

频谱诊断量到我们的 δ 有 58% 的能量在 28 cycles/image 以上，而天花板配置的 δ
**比我们还高频**（r50 44 vs 36）。所以 `resize` 有可能把 δ 推向一个已被验证是错误的
方向。两个都跑，顺带能回答「高频到底重不重要」。

## 实现约定

- **参数每步抽一次，干净图和对抗图共用同一份**。`SVALoss` 比较的是两者特征的余弦，
  还要用干净图的 CLS 注意力加权 —— 两边变换不一致，特征在空间上就对不齐，损失变噪声。
- **批级施加**（整批同一个变换），与 torchattacks 的 DIFGSM 一致。逐样本不同尺寸没法
  批处理，而跨 10,000 步的多样性已经足够。
- **输出尺寸恒为输入尺寸**，token 数不变，ViT 那边不用改，显存也不变。
- **在归一化之后施加**，于是 `value=0` 的 padding 等于用数据集均值补边。归一化之前补 0
  是纯黑，归一化后变成很强的负值，分布偏移大得多。
"""

import torch
import torch.nn.functional as F

MODES = ("none", "resize", "shift")


class InputDiversity:
    """按需给损失路径施加随机变换。`mode="none"` 时是彻底的空操作。

    Args:
        mode: `none` / `resize`（缩放+padding）/ `shift`（只平移）。
        prob: 每步施加的概率，其余步数原样通过。0.7 是文献常用值。
        low: `resize` 专用，最小缩放比例。0.85 → 224 最小缩到 190。
        max_shift: `shift` 专用，最大平移像素数（各方向）。
    """

    def __init__(self, mode: str = "none", prob: float = 0.7,
                 low: float = 0.85, max_shift: int = 16) -> None:
        if mode not in MODES:
            raise ValueError(f"mode 只能是 {'/'.join(MODES)}，收到 {mode!r}")
        self.mode, self.prob, self.low, self.max_shift = mode, prob, low, max_shift

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    def sample(self, size: int):
        """抽一次变换参数。返回 None 表示这步不变换。**每步只调一次**。"""
        if not self.enabled or torch.rand(1).item() > self.prob:
            return None
        if self.mode == "resize":
            rnd = int(torch.randint(int(size * self.low), size, (1,)).item())
            pad = size - rnd
            left = int(torch.randint(0, pad + 1, (1,)).item())
            top = int(torch.randint(0, pad + 1, (1,)).item())
            return ("resize", rnd, left, top, pad)
        s = self.max_shift
        dx = int(torch.randint(-s, s + 1, (1,)).item())
        dy = int(torch.randint(-s, s + 1, (1,)).item())
        if dx == 0 and dy == 0:
            return None
        return ("shift", dx, dy)

    @staticmethod
    def apply(x: torch.Tensor, params) -> torch.Tensor:
        """施加抽好的变换。`params=None` 时原样返回（连拷贝都不做）。

        两种变换都可导，梯度能穿回 x —— padding 区域自然得到零梯度，缩放会把梯度
        插值回原分辨率，这正是 DI 的预期行为。
        """
        if params is None:
            return x
        if params[0] == "resize":
            _, rnd, left, top, pad = params
            x = F.interpolate(x, size=(rnd, rnd), mode="bilinear", align_corners=False)
            return F.pad(x, (left, pad - left, top, pad - top), value=0.0)
        _, dx, dy = params
        # 先四周补零再按偏移裁回原尺寸 = 纯平移，不重采样，谱形不变
        s = max(abs(dx), abs(dy))
        h, w = x.shape[-2], x.shape[-1]
        x = F.pad(x, (s, s, s, s), value=0.0)
        return x[..., s + dy:s + dy + h, s + dx:s + dx + w]


if __name__ == "__main__":
    x = torch.rand(2, 3, 224, 224, requires_grad=True)
    for mode in ("resize", "shift"):
        di = InputDiversity(mode=mode, prob=1.0)
        p = di.sample(224)
        y = di.apply(x, p)
        y.sum().backward()
        print(f"{mode:<7} params={p}  输出 {tuple(y.shape)}  "
              f"梯度非零元素 {int((x.grad != 0).sum())}/{x.numel()}")
        x.grad = None
    di = InputDiversity(mode="none")
    print(f"none    空操作逐位相同: {di.apply(x, di.sample(224)) is x}")
