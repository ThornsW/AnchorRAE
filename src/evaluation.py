"""评估：攻击强度（A/B/C 置换检验）+ 端到端可逆性。

## A/B/C 是干什么的

整篇论文的立论是「逐图扰动比通用扰动强」。训练日志里的 `per_image_ratio` 只能说明
δ 随图**变化**，不能说明这种变化**有用** —— 生成器可能只是对输入敏感，δ 跟着抖，
但抖的方向对攻击没贡献。

置换检验把两者分开：

| | 配对方式 | 保留了什么 |
|---|---|---|
| **A** | 图 i 配 δ_i | 变化 ✓ 对应 ✓ |
| **B** | 所有图配 δ̄（数据集平均） | 都没有 —— 等价于通用扰动（UAP） |
| **C** | 图 i 配 δ_j（随机错配） | 变化 ✓ 对应 ✗ |

**关键对比是 A vs C**：两者用的扰动集合完全相同，只是打乱了配对。

- A ≫ C → 逐图适配真实有效，锚点机制立住
- A ≈ C → 变化只是噪声，攻击增益不存在，卖点只剩安全性
- B → 通用扰动的参照线

## 攻击强度用什么指标

**愚弄率（fooling rate）**：目标模型 top-1 预测发生改变的图片比例。与 dSVA 一致，
且**不需要真值标签** —— 正好匹配本方案「面向无标注数据集」的设定。
"""

import numpy as np
import torch
import torch.nn as nn

from anchor import protect, quantize, recover
from dsva_utils import get_logger, progress

log = get_logger(__name__)


@torch.no_grad()
def collect(generator, scheme, loader, device, num_images: int):
    """跑一遍数据，收集原图和对应的 δ。

    δ 直接量化成整数存 int8（取值范围 ±eps ⊂ [-128,127]），这既是部署时的真实形态，
    也让显存/内存占用降到 1/4。

    Returns:
        imgs_u8: (N, 3, H, W) uint8 原图
        deltas:  (N, 3, H, W) int8  量化后的扰动，锚点处已置零
    """
    assert not generator.training, "评估必须在 eval() 模式下 —— 见 AGENTS.md 的 BatchNorm/Dropout 说明"

    index = scheme.torch_indices(device)
    mask = scheme.torch_mask(device)
    eps_int = int(round(generator.eps * 255))

    imgs, deltas = [], []
    total = 0
    for img, _ in progress(loader, desc="生成扰动"):
        img = img.to(device, non_blocking=True).float()      # 锁 fp32
        z = scheme.seed(img, index=index)
        delta = generator(z) * mask

        d_int = torch.clamp(torch.round(delta * 255.0), -eps_int, eps_int)
        imgs.append((img * 255.0).round().to(torch.uint8).cpu())
        deltas.append(d_int.to(torch.int8).cpu())

        total += img.shape[0]
        if total >= num_images:
            break

    imgs = torch.cat(imgs)[:num_images]
    deltas = torch.cat(deltas)[:num_images]
    log.info(f"收集了 {len(imgs)} 张图，δ 取值范围 [{deltas.min()}, {deltas.max()}]")
    return imgs, deltas


def derangement(n: int, seed: int = 0) -> torch.Tensor:
    """随机排列且保证没有任何位置映射到自己 —— C 组不能让图配到自己的 δ。"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    fixed = (perm == torch.arange(n)).nonzero(as_tuple=True)[0]
    for i in fixed:                       # 把不动点跟下一个位置换掉
        j = (i + 1) % n
        perm[i], perm[j] = perm[j].clone(), perm[i].clone()
    assert (perm != torch.arange(n)).all(), "仍有不动点"
    return perm


def pairings(deltas: torch.Tensor, seed: int = 0) -> dict[str, torch.Tensor]:
    """构造 A/B/C 三组扰动。B 的均值在整数域上重新量化，与实际部署一致。"""
    mean = deltas.float().mean(dim=0, keepdim=True).round().to(torch.int8)
    return {
        "A 逐图（本方案）": deltas,
        "B 通用（δ 的平均）": mean.expand_as(deltas),
        "C 错配（打乱对应）": deltas[derangement(len(deltas), seed)],
    }


@torch.no_grad()
def fooling_rate(model, normalize, imgs_u8, deltas, device, batch_size: int = 64) -> float:
    """目标模型 top-1 预测改变的比例。不需要真值标签。"""
    changed, total = 0, 0
    for i in range(0, len(imgs_u8), batch_size):
        x = imgs_u8[i:i + batch_size].to(device).float() / 255.0
        d = deltas[i:i + batch_size].to(device).float() / 255.0
        adv = torch.clamp(x + d, 0.0, 1.0)
        p_clean = model(normalize(x)).argmax(1)
        p_adv = model(normalize(adv)).argmax(1)
        changed += (p_clean != p_adv).sum().item()
        total += len(x)
    return changed / max(total, 1)


def reversibility(imgs_u8: torch.Tensor, deltas: torch.Tensor, scheme) -> dict[str, float]:
    """端到端可逆性：保护 → 恢复 → 与原图逐位比对。

    这是真正的验收 —— 走的是 uint8 整数通路，包含量化和截断，和实际部署一致。
    """
    x = imgs_u8.numpy()
    d = deltas.numpy().astype(np.float32)

    xp, overflow = protect(x, d, scheme.mask)
    xr = recover(xp, d, scheme.mask)

    def psnr(a, b) -> float:
        mse = float(((a.astype(np.float64) - b) ** 2).mean())
        return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)

    ys, xs = scheme.coords[:, 0], scheme.coords[:, 1]
    wrong = int((xr != x).sum())

    return {
        "锚点未被改动": bool(np.array_equal(x[:, :, ys, xs], xp[:, :, ys, xs])),
        "种子可从 x_p 读回": bool(np.array_equal(
            scheme.seed(x / 255.0), scheme.seed(xp / 255.0))),
        "溢出像素占比": overflow / x.size,
        "恢复错误像素占比": wrong / x.size,
        "误差全部来自溢出": wrong == overflow,
        "恢复 PSNR": psnr(xr, x),        # 目标：越高越好，∞ 表示逐位无损
        "受保护图 PSNR": psnr(xp, x),    # 隐蔽性：ε 定死后这个数基本是固定的
    }


def load_target(name: str, device):
    """从 timm 加载目标模型 + 它自己的归一化。各模型的均值方差不同，不能混用。"""
    import timm
    import torchvision.transforms as T

    model = timm.create_model(name, pretrained=True).eval().to(device)
    cfg = timm.data.resolve_data_config(model.pretrained_cfg)
    return model, T.Normalize(mean=cfg["mean"], std=cfg["std"])
