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
    """

    def __init__(self, eps: float, patch: int = 16) -> None:
        super().__init__(inception=False)
        self.eps = eps
        self.patch = patch

    def forward(self, seed: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seed: 锚点种子，形状 (B, 3, H/patch, W/patch)，取值在 [0,1]。

        Returns:
            扰动 δ，形状 (B, 3, H, W)，取值在 [-eps, eps]。
        """
        # 每个锚点像素填满自己那个 patch×patch 的块 → 稠密的马赛克缩略图
        x = F.interpolate(seed, scale_factor=self.patch, mode="nearest")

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
        return self.eps * torch.tanh(x)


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
