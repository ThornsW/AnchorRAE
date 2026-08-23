"""AnchorRAE 的扰动生成器。

在 dSVA 生成器的基础上改两处，主体（3 层下采样 + 6 残差块 + 2 层上采样）复用不动：

1. 输入从「干净图」换成「锚点种子」，前面加一步最近邻上采样把 14×14 铺回 224×224
2. 输出从「对抗图像 [0,1]」换成「扰动 δ ∈ [-ε, ε]」

改动理由见 AGENTS.md「代码基座」一节。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from generator import Generator, ngf


def rms_cap_from(cfg: dict) -> float:
    """从 env.json / args 字典解出硬约束的 RMS 上限，未开启或走软约束时返回 0。

    PSNR 与 MSE 的关系是 `PSNR = -10·log10(MSE)`（[0,1] 尺度），所以
    目标 PSNR 对应的 RMS 上限就是 `10^(-P/20)`。例如 28 dB → 0.0398。

    评估侧四个脚本（evaluate / evaluate_ssl / probe_spectrum / visualize）都调它，
    保证「硬约束改变了 δ」这件事一定被读回 —— 不读回图就解不开。
    """
    target = float(cfg.get("psnr_target", 0.0) or 0.0)
    if target <= 0 or cfg.get("psnr_mode", "hard") != "hard":
        return 0.0
    return 10.0 ** (-target / 20.0)


class GlobalBranch(nn.Module):
    """瓶颈处的轻量全局分支：池化 → 自注意力 → 放回主干。

    ## 补的是「视野」，不是「信息」

    生成器是纯卷积，6 个残差块的 3×3 卷积累积起来感受野约 100×100 —— 图像左上角的
    内容影响不到右下角的扰动。而代理模型是 ViT，从第一层起每个 token 就能看到所有
    其他 token。这条支路给主干补上缺失的全图信息交换。

    ## 为什么池化到 14×14

    1. **算量**：注意力的成本是 token 数的平方。56×56 = 3136 个 token → 984 万；
       14×14 = 196 个 token → 3.8 万，可以忽略。
    2. **对齐**（更重要）：**196 正好是 ViT-B/16 把 224×224 切出的 token 数**。全局
       交换发生在与代理模型完全相同的空间粒度上，不是随便挑的尺寸。

    ## 输出 1×1 卷积零初始化

    训练起点与不加这条支路**逐位相同** —— 支路输出恒为零，加回主干等于没加。它必须
    在训练中自己挣出贡献。这样新分支不会一上来就把已经能工作的东西搅乱。
    ResNet 的 zero-init residual、LoRA 都是这个套路。

    ## dropout 设为 0

    残差块里已经有 `Dropout(0.5)`，而项目里有一条硬记录：训练模式的 dropout 会凭空
    制造逐图差异，把 `per_image_ratio` 顶高。再加一处随机性只会让那个指标更难读。
    """

    def __init__(self, ch: int = ngf * 4, tokens: int = 14,
                 depth: int = 2, heads: int = 8) -> None:
        super().__init__()
        self.tokens = tokens
        self.pool = nn.AdaptiveAvgPool2d(tokens)
        self.pos = nn.Parameter(torch.zeros(1, tokens * tokens, ch))
        layer = nn.TransformerEncoderLayer(
            d_model=ch, nhead=heads, dim_feedforward=ch * 4,
            dropout=0.0, batch_first=True, norm_first=True)
        # enable_nested_tensor 对 norm_first 无效，显式关掉免得每次构造都告警
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth,
                                             enable_nested_tensor=False)
        self.out = nn.Conv2d(ch, ch, kernel_size=1)
        nn.init.zeros_(self.out.weight)      # ← 零初始化：起点等价于不加这条支路
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        t = self.pool(x)                                    # (B, C, 14, 14)
        t = t.flatten(2).transpose(1, 2) + self.pos         # (B, 196, C)
        t = self.encoder(t)
        t = t.transpose(1, 2).reshape(b, c, self.tokens, self.tokens)
        t = F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)
        return x + self.out(t)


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
        rms_cap: δ 的每图 RMS 上限（[0,1] 尺度），**0 = 关闭，与原来逐位等价**。
            由 `--psnr-target` + `--psnr-mode hard` 换算而来，见 `rms_cap_from`。

            **动机**：`ε·tanh` 只限制单个像素的最大值，限制不了「有多少像素同时顶到
            上界」。实测 ε=16 时 `saturation_eps` = 0.58，也就是 58% 的像素贴着 ±ε，
            受保护图 PSNR 只有 25.2 dB。这个上限把总能量卡住，逼生成器重新分配。

            **它问的是「同样的能量，非均匀分配能不能打赢均匀分配」** —— 28 dB 对应的
            能量恰好等于「ε≈11.6 全部用满」，所以判据是跟等能量的 ε 比 ASR，
            跟原来的 ε 比 PSNR 没有意义。

            ⚠️ **会改变 δ**，所以必须存进 env.json 并在评估时读回，否则图解不开。
            开启时 `probe_spectrum.py` 里标着 "raw" 的那一档其实已经掩码+缩放过了。
        mask_source: `AnchorScheme`，只在 `rms_cap > 0` 时需要 —— RMS 要在锚点清零
            之后算才准。掩码由密钥派生，不进 state_dict。
    """

    # 与 F.interpolate 的 align_corners 约定对齐：非最近邻时按「像素是面积」处理，
    # 种子像素落在自己那个 patch 的中心。align_corners=True 会把边角像素钉死在
    # 图像角上，导致缩放比例不是整数倍，与锚点的分块几何对不上。
    _NEEDS_ALIGN = ("bilinear", "bicubic")
    UPSAMPLE_MODES = ("nearest", "bilinear", "bicubic")
    COORD_MODES = ("none", "offset", "full")

    def __init__(self, eps: float, patch: int = 16, tanh_temp: float = 1.0,
                 input_mode: str = "seed", upsample: str = "nearest",
                 coord: str = "none", coord_source=None,
                 global_branch: bool = False,
                 rms_cap: float = 0.0, mask_source=None) -> None:
        super().__init__(inception=False)
        if input_mode not in ("seed", "image"):
            raise ValueError(f"input_mode 只能是 seed 或 image，收到 {input_mode!r}")
        if upsample not in self.UPSAMPLE_MODES:
            raise ValueError(f"upsample 只能是 {'/'.join(self.UPSAMPLE_MODES)}，"
                             f"收到 {upsample!r}")
        if coord not in self.COORD_MODES:
            raise ValueError(f"coord 只能是 {'/'.join(self.COORD_MODES)}，收到 {coord!r}")
        if coord != "none" and input_mode == "image":
            raise ValueError("coord 与 input_mode='image' 不兼容 —— 干净图输入没有"
                             "分块结构，块内偏移无意义。天花板配置请用 coord='none'")
        if coord != "none" and coord_source is None:
            raise ValueError(f"coord={coord!r} 需要传 coord_source（AnchorScheme），"
                             "坐标通道由密钥派生，必须与训练时一致")
        self.eps = eps
        self.patch = patch
        self.tanh_temp = tanh_temp
        self.input_mode = input_mode
        self.upsample = upsample
        self.coord = coord
        if rms_cap > 0 and mask_source is None:
            raise ValueError("rms_cap > 0 需要传 mask_source（AnchorScheme）—— RMS 必须在"
                             "锚点清零之后算，才等于受保护图的真实误差")
        self.rms_cap = rms_cap
        # 掩码由密钥派生，恢复端能重算 → persistent=False，不进 state_dict
        self.register_buffer("anchor_mask",
                             mask_source.torch_mask() if rms_cap > 0 else None,
                             persistent=False)

        # 坐标通道由密钥派生，恢复端能重算 —— 所以 persistent=False，不进 state_dict，
        # 老 checkpoint 照样能加载，新 checkpoint 也不携带冗余数据
        off, grid = (coord_source.coord_channels(coord) if coord != "none"
                     else (None, None))
        self.register_buffer("coord_offset", off, persistent=False)
        self.register_buffer("coord_grid", grid, persistent=False)

        in_ch = 3 + (2 if off is not None else 0) + (2 if grid is not None else 0)
        if in_ch != 3:                       # 换掉首层卷积以吃下多出来的通道
            self.block1 = nn.Sequential(
                nn.ReflectionPad2d(3),
                nn.Conv2d(in_ch, ngf, kernel_size=7, padding=0, bias=False),
                nn.BatchNorm2d(ngf),
                nn.ReLU(True),
            )
        self.global_branch = GlobalBranch() if global_branch else None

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
            if self.coord_offset is not None:
                # 块内偏移**恒用 nearest 放大** —— 它是每块一个的离散属性，插值会把
                # 语义抹掉（哪怕种子本身用的是 bilinear）
                off = F.interpolate(self.coord_offset, scale_factor=self.patch,
                                    mode="nearest")
                x = torch.cat([x, off.expand(x.shape[0], -1, -1, -1)], dim=1)
            if self.coord_grid is not None:
                # 绝对位置是逐像素的，所以在放大**之后**才拼接
                x = torch.cat([x, self.coord_grid.expand(x.shape[0], -1, -1, -1)], dim=1)
        else:
            x = seed          # 干净图已经是全分辨率，不需要上采样

        # 以下主体与 dSVA 完全一致
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        if self.global_branch is not None:    # 全图信息交换，插在主干中段
            x = self.global_branch(x)
        x = self.resblock4(x)
        x = self.resblock5(x)
        x = self.resblock6(x)
        x = self.upsampl1(x)
        x = self.upsampl2(x)
        x = self.blockf(x)

        # 直接产出 δ，天然落在 [-eps, eps]，不需要事后 clamp
        delta = self.eps * torch.tanh(x / self.tanh_temp)
        if self.rms_cap > 0:
            # 先清零锚点（部署时本来就会清），算出来的 RMS 才等于受保护图的真实误差；
            # 再把超标的整批整体缩回去。调用方随后那次 `* mask` 是幂等的，不用改。
            #
            # 梯度会穿过这一步：超标时 scale = cap/rms 依赖 δ 自身，等于告诉生成器
            # 「整体放大没用，会被缩回来」，只能去学怎么把有限的能量放对位置。
            delta = delta * self.anchor_mask
            rms = delta.flatten(1).pow(2).mean(1).sqrt().clamp_min(1e-12)
            delta = delta * (self.rms_cap / rms).clamp(max=1.0).view(-1, 1, 1, 1)
        return delta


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
