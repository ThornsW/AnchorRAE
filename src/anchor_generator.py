"""AnchorRAE 的扰动生成器。

在 dSVA 生成器的基础上改两处，主体（3 层下采样 + 6 残差块 + 2 层上采样）复用不动：

1. 输入从「干净图」换成「锚点种子」，前面加一步最近邻上采样把 14×14 铺回 224×224
2. 输出从「对抗图像 [0,1]」换成「扰动 δ ∈ [-ε, ε]」

改动理由见 AGENTS.md「代码基座」一节。
"""

import torch
import torch.nn.functional as F

from generator import Generator


class AnchorGenerator(Generator):
    """锚点种子 → 扰动 δ。

    Args:
        eps: L∞ 扰动上界，[0,1] 尺度（例如 10/255）。
        patch: 锚点分块边长。种子每个位置代表原图一个 patch×patch 的块，
            上采样倍率就是它。默认 16 → 14×14 的种子铺成 224×224。
        tanh_temp: tanh 的温度 τ，`δ = ε·tanh(x/τ)`。**默认 1.0 与原来逐位等价**
            （除以 1.0 在浮点上是精确的），所以老 checkpoint 和在跑的实验都不受影响。

            τ 只影响梯度，不影响 δ 的取值范围：`dδ/dx = (ε/τ)(1 − tanh²(x/τ))`。
            实测 `saturation` 全程 0.87，也就是大部分像素贴着 ±ε，此处 tanh 的导数
            只剩峰值的约 1/50，这些像素几乎收不到梯度、方向错了也调不回来。τ > 1
            把曲线拉平，同样的 x 落得离饱和区更远，梯度活得久一些。

            **代价**：网络可以把 x 整体放大来抵消，所以 τ 未必真能长期缓解饱和 ——
            要看 `saturation_eps`（贴着 ε 的比例，与批内峰值无关）才判断得出来。
            这是个待消融的超参，不是已验证的改进。
        input_mode: 生成器吃什么。

            - `"seed"`（默认）：吃锚点种子。**这是本方案，可逆。**
            - `"image"`：吃干净图，等价于 dSVA 的做法。**⚠️ 不可逆，只能做诊断。**

            `"image"` 存在的唯一理由是当参照系：它与 `"seed"` 的差距，就是
            「为了可逆而牺牲的攻击强度」。恢复端拿不到干净图，所以这个模式
            产出的扰动**减不回去**，绝不能用于实际保护。
        upsample: 种子放大到全分辨率的方式。**默认 `"nearest"` 与原来逐位等价。**
            `input_mode="image"` 时不需要放大，本参数无效。

            - `"nearest"`（默认）：每个种子像素复制成 patch×patch 一块 → 马赛克，
              块与块之间是硬边界
            - `"bilinear"` / `"bicubic"`：插值，块边界被抹平

            **动机（`scripts/probe_spectrum.py` 的实测结果）**：最近邻放大的硬边界
            会被生成器学进 δ，在频谱上留下一个周期恰好等于 patch 的尖峰。四个 patch
            取值全部命中这个预测，天花板配置（吃干净图、不需要放大）几乎没有该尖峰，
            所以确认是放大方式造成的，不是掩码。

            m=3136 时这个尖峰占 δ 总能量约 10%，而且 δ 中「每张图都相同」的那部分
            有 **65% 就是它** —— 而通用扰动的实测攻击力接近零（B 组 1~2%）。也就是
            说约十分之一的扰动预算花在一个已知打不动模型的成分上。

            ⚠️ **但这只是相关性，不是因果**：表现最好的 m=3136 恰恰尖峰最强，被 m
            本身混淆了。换成 `"bilinear"` 重训一次、比 `scripts/evaluate.py` 的
            结果，是唯一能分清因果的办法。ASR 涨=有害，不变=无害，跌=反而有用。

            **不影响可逆性**：无论哪种放大方式，锚点位置的 δ 都被掩码清零，种子
            仍然从受保护图上原样读回。但**参数必须存进 env.json 并在评估时读回**，
            否则重建出的 δ 与保护时不一致，图就解不开了。
    """

    # 与 F.interpolate 的 align_corners 约定对齐：非最近邻时按「像素是面积」处理，
    # 种子像素落在自己那个 patch 的中心。align_corners=True 会把边角像素钉死在
    # 图像角上，导致缩放比例不是整数倍，与锚点的分块几何对不上。
    _NEEDS_ALIGN = ("bilinear", "bicubic")
    UPSAMPLE_MODES = ("nearest", "bilinear", "bicubic")

    def __init__(self, eps: float, patch: int = 16, tanh_temp: float = 1.0,
                 input_mode: str = "seed", upsample: str = "nearest") -> None:
        super().__init__(inception=False)
        if input_mode not in ("seed", "image"):
            raise ValueError(f"input_mode 只能是 seed 或 image，收到 {input_mode!r}")
        if upsample not in self.UPSAMPLE_MODES:
            raise ValueError(f"upsample 只能是 {'/'.join(self.UPSAMPLE_MODES)}，"
                             f"收到 {upsample!r}")
        self.eps = eps
        self.patch = patch
        self.tanh_temp = tanh_temp
        self.input_mode = input_mode
        self.upsample = upsample

    def forward(self, seed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seed: `input_mode="seed"` 时是锚点种子 (B, 3, H/patch, W/patch)；
                `input_mode="image"` 时是干净图 (B, 3, H, W)。取值都在 [0,1]。

        Returns:
            扰动 δ，形状 (B, 3, H, W)，取值在 [-eps, eps]。
        """
        if self.input_mode == "seed":
            # nearest：每个锚点像素填满自己那个 patch×patch 的块 → 马赛克，有硬边界
            # bilinear/bicubic：插值，块边界被抹平（见 upsample 参数的说明）
            kw = ({"align_corners": False}
                  if self.upsample in self._NEEDS_ALIGN else {})
            x = F.interpolate(seed, scale_factor=self.patch,
                              mode=self.upsample, **kw)
        else:
            x = seed          # 干净图已经是全分辨率，不需要上采样

        # 以下主体与 dSVA 完全一致
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        x = self.resblock4(x)
        x = self.resblock5(x)
        x = self.resblock6(x)
        x = self.upsampl1(x)
        x = self.upsampl2(x)
        x = self.blockf(x)

        # 直接产出 δ，天然落在 [-eps, eps]，不需要事后 clamp
        return self.eps * torch.tanh(x / self.tanh_temp)


if __name__ == "__main__":
    eps = 10 / 255
    g = AnchorGenerator(eps=eps).eval()

    seed = torch.rand(2, 3, 14, 14)
    with torch.no_grad():
        delta = g(seed)

    print(f"seed  {tuple(seed.shape)}")
    print(f"delta {tuple(delta.shape)}  range [{delta.min():.4f}, {delta.max():.4f}]")
    print(f"eps   ±{eps:.4f}  越界: {(delta.abs() > eps).sum().item()}")

    # 逐图种子必须产生逐图扰动，否则就退化成 UAP 了
    d0, d1 = delta[0], delta[1]
    print(f"两张图 δ 的 L2 距离: {(d0 - d1).norm():.4f}（趋近 0 = 退化）")
