"""InfoNCE 版的特征损失，作为 dSVA 余弦损失的替代品。

`losses.py` 是 dSVA 官方实现，逐字未改，所以变体另起一份。

## 两者的区别：往哪推

| | `SVALoss`（余弦） | `SVAInfoNCELoss` |
|---|---|---|
| 要求 | x' 的特征**远离** x | 远离 x，**并且相对靠近同批的其他图** |
| 用到别的图吗 | 不用 | 用，同批 B−1 张当负样本 |
| 一句话 | 「别像你自己」 | 「去像别人」 |

InfoNCE 是更强的要求。RAEncoder（CVPR 2025，Eq. 9）和 AdvCLIP 打自监督编码器
都用它。梯度尺度也更稳 —— softmax 天然归一化。

**特征提取、facet 选择、CLS 注意力加权全部沿用 `SVALoss`，只换最后的比较方式。**
这样两者可以直接对比，差异只来自损失本身。

## ⚠️ 损失值不可跨类型比较

余弦损失落在 [−1, 1]；InfoNCE 是 log-softmax，落在 **[−2/τ − log B, 0]**
（上界 0 = 攻击完全失败，下界对应「自己相似度 −1、别人 +1」的极端）。
τ=0.1、B=32 时下界约 −23.5。**两者不同量纲，数值不能对比。**

而且 AGENTS.md 那条方法论结论仍然成立：**训练损失和真实迁移能力负相关，
好坏只能跑 `evaluate.py` / `evaluate_ssl.py` 判断。**

## 数学

    L = log [ exp(sim(f', f_i)/τ) / Σ_k exp(sim(f', f_k)/τ) ]

最小化它 = 让受保护图与**自己的**干净版本的相似度，在整批里排得越低越好。
与 RAEncoder Eq. 9 一致。τ 默认 0.1（对比学习的常用取值，论文没给）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import SVALoss


class SVAInfoNCELoss(SVALoss):
    """把 `SVALoss` 的余弦相似度换成 InfoNCE，其余完全一致。

    Args:
        model / layer / facet / attn_layer: 与 `SVALoss` 相同。
        temperature: InfoNCE 的温度 τ。越小越挑剔（只关心最像的那几个）。
            RAEncoder 没给这个值，0.1 是对比学习的常用取值。
    """

    def __init__(self, model, layer: int, facet: str, attn_layer: int,
                 temperature: float = 0.1):
        super().__init__(model=model, layer=layer, facet=facet, attn_layer=attn_layer)
        self.temperature = temperature

    def forward(self, img: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: 归一化后的干净图 (B, C, H, W)。
            adv: 归一化后的受保护图 (B, C, H, W)。

        Returns:
            标量。**最小化**它 → 受保护图的特征被推离自己的干净版本。
        """
        # 这一段与 SVALoss 完全相同：取 facet 特征 + 用干净图的 CLS 注意力加权
        img_feats, attn = self.model.get_feats_and_attn(
            img, layer=self.layer, facet=self.facet, attn_layer=self.attn_layer
        )
        adv_feats, _ = self.model.get_feats_and_attn(
            adv, layer=self.layer, facet=self.facet, attn_layer=-1
        )

        if attn is not None:
            attn = attn.detach()                    # (B, heads, N, N)
            attn = attn[:, :, 0, 1:]                # CLS 那一行，去掉 CLS 自己
            attn = attn.mean(dim=1, keepdim=True)   # 各头平均
            attn = attn.unsqueeze(-1) * 100         # 与上游一致；对余弦是无操作，
                                                    # 逐 token 的相对权重才是重点
            img_feats = img_feats * attn
            adv_feats = adv_feats * attn

        # 以下是唯一的改动。展平成 (B, D) 后归一化，点积就是余弦
        f_img = F.normalize(img_feats.reshape(img_feats.shape[0], -1), dim=-1)
        f_adv = F.normalize(adv_feats.reshape(adv_feats.shape[0], -1), dim=-1)

        # (B, B)：第 i 行是「第 i 张受保护图」对「所有干净图」的相似度
        logits = f_adv @ f_img.t() / self.temperature

        # 对角线是「自己对自己」。log_softmax 后取对角，最小化 → 把自己排下去
        return F.log_softmax(logits, dim=1).diagonal().mean()


class MultiLayerSVALoss(SVALoss):
    """多层特征损失（IV-C-3）：各层余弦相似度取平均。

    - 注意力加权统一来自 `attn_layer`（默认 10），只有特征层变化
    - 按层**取平均**而不是求和，损失量级与单层相同，代理权重仍是 0.5/0.5
    - 一次前向同时挂多层 hook（`ViT._register_hooks` 本来就接受层列表），
      不为每层各跑一遍 ViT；特征后处理与 `ViT.get_feats_and_attn` 逐行一致

    数学上等于对每层各建一个 `SVALoss(layer=l, attn_layer=attn_layer)` 再平均。
    只有一层时 `build_criterion` 直接返回 `SVALoss`，与既有实验逐位相同。
    """

    def __init__(self, model, layers: list[int], facet: str, attn_layer: int):
        super().__init__(model=model, layer=layers[0], facet=facet, attn_layer=attn_layer)
        self.layers = list(layers)

    def _extract(self, x: torch.Tensor, with_attn: bool):
        vit = self.model
        vit._feats = {}
        vit._register_hooks(layers=self.layers, facet=self.facet)
        if with_attn and self.attn_layer >= 0:
            vit._register_hooks(layers=[self.attn_layer], facet="attn")
        vit.model(x)
        vit._unregister_hooks()

        feats = []
        for layer in self.layers:
            f = vit._feats[(layer, self.facet)]          # (B, heads, t, head_dim)
            if self.facet == "token":
                f = f.unsqueeze(1)
            f = f[:, :, 1:, :]                           # 去掉 CLS
            f = f.permute(0, 2, 3, 1).flatten(start_dim=-2, end_dim=-1).unsqueeze(dim=1)
            feats.append(f)
        attn = vit._feats[(self.attn_layer, "attn")] if with_attn and self.attn_layer >= 0 else None
        return feats, attn

    def forward(self, img: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
        img_feats, attn = self._extract(img, with_attn=True)
        adv_feats, _ = self._extract(adv, with_attn=False)

        if attn is not None:                              # 与 SVALoss 相同的加权
            attn = attn.detach()[:, :, 0, 1:].mean(dim=1, keepdim=True).unsqueeze(-1) * 100

        losses = []
        for fi, fa in zip(img_feats, adv_feats):
            if attn is not None:
                fi, fa = fi * attn, fa * attn
            losses.append(torch.cosine_similarity(
                x1=fi.reshape(fi.shape[0], -1), x2=fa.reshape(fa.shape[0], -1), dim=-1,
            ).mean())
        return torch.stack(losses).mean()


def build_criterion(kind: str, model, layer: int | list[int], facet: str, attn_layer: int,
                    temperature: float = 0.1) -> nn.Module:
    """按名字造损失。`kind` 取 `cosine`（dSVA 原版）或 `infonce`。

    `layer` 可以是列表：多于一层时用 `MultiLayerSVALoss`（只支持 cosine）。
    """
    layers = list(layer) if isinstance(layer, (list, tuple)) else [layer]
    if len(layers) > 1:
        if kind != "cosine":
            raise ValueError("多层特征损失只实现了 cosine")
        return MultiLayerSVALoss(model=model, layers=layers, facet=facet, attn_layer=attn_layer)
    layer = layers[0]
    if kind == "cosine":
        return SVALoss(model=model, layer=layer, facet=facet, attn_layer=attn_layer)
    if kind == "infonce":
        return SVAInfoNCELoss(model=model, layer=layer, facet=facet,
                              attn_layer=attn_layer, temperature=temperature)
    raise ValueError(f"未知的损失类型 {kind!r}，只支持 cosine / infonce")
