"""训练时的监控指标。

最重要的是 `delta_stats` 里的 `per_image_ratio` —— 它是整个方案的 Go/No-Go 依据。

把逐图扰动拆成两部分：

    δ_i = δ̄ + Δ_i        δ̄  = 一批里 δ 的均值（通用成分）
                          Δ_i = 这张图特有的成分

    per_image_ratio = ‖Δ_i‖ / ‖δ_i‖

这个数趋近 0，说明生成器忽略了种子、退化成通用扰动（UAP），方案的价值归零。
它同时也是「抗平均攻击的强度」——攻击者对整个数据集求平均能剥掉的正好是 δ̄，
剩下的正好是 Δ_i。详见 AGENTS.md。
"""

import math

import torch


@torch.no_grad()
def delta_stats(delta: torch.Tensor, eps: float | None = None) -> dict[str, float]:
    """δ 的跨图差异统计。

    Args:
        delta: (B, 3, H, W) 一个批次的扰动。
        eps: L∞ 上界，[0,1] 尺度。传了才会多算一个 `saturation_eps`。

    Returns:
        per_image_ratio: ‖Δ_i‖/‖δ_i‖ 的批内均值。**主要监控对象。**
        pairwise_rms:    两两 RMS 距离的均值，同一件事的另一种看法，量纲是像素值。
        delta_rms:       δ 自身的 RMS 幅度，用来确认扰动没有塌成 0。
        saturation:      |δ| 贴着**批内最大值**的比例。接近 1 说明 tanh 饱和了，
                         这时梯度会变小，训练可能停滞。
        saturation_eps:  |δ| 贴着 **ε** 的比例（需要传 eps）。

    `saturation` 与 `saturation_eps` 的区别在调 tanh 温度时才显出来：前者的基准是
    批内峰值，δ 整体缩小时峰值跟着缩，比值可以纹丝不动；后者的基准 ε 是固定的，
    才看得出「δ 到底还贴不贴着上界」。调温度时以 `saturation_eps` 为准。
    """
    b = delta.shape[0]
    flat = delta.reshape(b, -1).float()

    universal = flat.mean(dim=0, keepdim=True)          # δ̄
    deviation = flat - universal                        # Δ_i

    total_norm = flat.norm(dim=1).clamp_min(1e-12)
    ratio = (deviation.norm(dim=1) / total_norm).mean()

    # 两两距离：用 cdist 而不是展开成 B² 个张量，省显存
    pairwise = torch.cdist(flat, flat).sum() / max(b * (b - 1), 1)
    pairwise_rms = pairwise / flat.shape[1] ** 0.5

    peak = flat.abs().max().clamp_min(1e-12)
    out = {
        "per_image_ratio": ratio.item(),
        "pairwise_rms": pairwise_rms.item(),
        "delta_rms": flat.pow(2).mean().sqrt().item(),
        "saturation": (flat.abs() > 0.99 * peak).float().mean().item(),
    }
    if eps:
        out["saturation_eps"] = (flat.abs() > 0.99 * eps).float().mean().item()
    return out


@torch.no_grad()
def overflow_rate(img: torch.Tensor, delta: torch.Tensor) -> float:
    """`x + δ` 落到 [0,1] 之外的像素比例。

    这些像素会被截断，恢复时减不回去 —— 这个数决定论文里写「无损」还是「近无损」。
    """
    raw = img + delta
    return ((raw < 0) | (raw > 1)).float().mean().item()


@torch.no_grad()
def adv_psnr(img: torch.Tensor, delta: torch.Tensor) -> float:
    """受保护图相对原图的 PSNR（dB），[0,1] 尺度，含截断。

    **与恢复 PSNR 是两回事**：这里量的是 x_p 与 x 的差距（≈ δ 有多大，也就是
    隐蔽性），恢复 PSNR 量的是 x_r 与 x 的差距（只剩截断误差）。

    加它是为了让 `--psnr-target` 那两个开关能在训练日志里直接验收 —— 硬约束下
    这个数必须始终 ≥ 目标值，软约束下应当逐步爬向目标值。
    """
    mse = (torch.clamp(img + delta, 0.0, 1.0) - img).pow(2).mean().item()
    return float("inf") if mse <= 0 else 10.0 * math.log10(1.0 / mse)


def recovery_psnr_bound(overflow: float, eps: float) -> float:
    """按溢出率估算恢复 PSNR 的下界（dB），eps 用 [0,1] 尺度。

    假设每个溢出像素误差取满 eps，所以是最坏估计，实际值更高。
    """
    if overflow <= 0:
        return float("inf")
    return -10.0 * math.log10(overflow * eps**2)
