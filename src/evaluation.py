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

## 攻击强度用两个指标

| | 定义 | 谁在用 | 含不含模型自身的错误 |
|---|---|---|---|
| **愚弄率** | top-1 预测**改变**的比例 | dSVA | 不含 |
| **ASR** | 对抗样本**被分错**的比例（= 1 − 对抗准确率） | RAEncoder、SRAE 等 RAE 这条线 | **含** |

两个都报。ASR 数值更高但包含了模型本身约 20% 的基础错误率，愚弄率更保守但不是这个
领域的惯用报法。同时给出干净准确率，读者可以自行判断。

ASR 需要真值标签：数据集目录名（`000_spiny_lobster`）映射到 ImageNet-1k 的类别索引，
靠 `timm.data.ImageNetInfo` 的类别描述做字符串匹配，见 `build_label_map`。
"""

import re

import numpy as np
import torch
import torch.nn as nn

from anchor import protect, quantize, recover
from dsva_utils import get_logger, progress

log = get_logger(__name__)


def build_label_map(classes: list[str]) -> torch.Tensor:
    """ImageFolder 的类别索引 → ImageNet-1k 类别索引。

    目录名形如 `000_spiny_lobster`（`prepare_imagenet100.py` 生成，取类名逗号前第一段）。
    ImageNet-1k 每个类有多个别名，全部 sanitize 后建索引再匹配。

    Returns:
        长度为 len(classes) 的 int64 张量，匹配不上的位置为 -1。
    """
    from timm.data import ImageNetInfo

    info = ImageNetInfo("imagenet-1k")
    alias: dict[str, int] = {}
    for i in range(info.num_classes()):
        for part in info.index_to_description(i).split(","):
            key = re.sub(r"[^a-z0-9]+", "_", part.strip().lower()).strip("_")
            alias.setdefault(key, i)

    out = torch.full((len(classes),), -1, dtype=torch.long)
    for j, c in enumerate(classes):
        name = c.split("_", 1)[1] if "_" in c and c.split("_", 1)[0].isdigit() else c
        idx = alias.get(name)
        if idx is not None:
            out[j] = idx
    miss = int((out < 0).sum())
    if miss:
        log.warning(f"{miss}/{len(classes)} 个类别没能映射到 ImageNet-1k，这些图不计入 ASR")
    return out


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

    by_image = getattr(generator, "input_mode", "seed") == "image"
    if by_image:
        log.warning("生成器吃的是干净图（诊断模式）—— 这个配置不可逆，可逆性指标没有意义")

    imgs, deltas, labels = [], [], []
    total = 0
    for img, y in progress(loader, desc="生成扰动"):
        img = img.to(device, non_blocking=True).float()      # 锁 fp32
        z = img if by_image else scheme.seed(img, index=index)
        delta = generator(z) * mask

        d_int = torch.clamp(torch.round(delta * 255.0), -eps_int, eps_int)
        imgs.append((img * 255.0).round().to(torch.uint8).cpu())
        deltas.append(d_int.to(torch.int8).cpu())
        labels.append(y)

        total += img.shape[0]
        if total >= num_images:
            break

    imgs = torch.cat(imgs)[:num_images]
    deltas = torch.cat(deltas)[:num_images]
    labels = torch.cat(labels)[:num_images]
    log.info(f"收集了 {len(imgs)} 张图，δ 取值范围 [{deltas.min()}, {deltas.max()}]")
    return imgs, deltas, labels


def derangement(n: int, seed: int = 0) -> torch.Tensor:
    """随机排列且保证没有任何位置映射到自己 —— C 组不能让图配到自己的 δ。"""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    fixed = (perm == torch.arange(n)).nonzero(as_tuple=True)[0]
    for i in fixed:                       # 把不动点跟下一个位置换掉
        # 相邻两个不动点时，前一次交换已经把这个位置换走了；再换一次会造出新的不动点
        if perm[i] != i:
            continue
        j = (i + 1) % n
        perm[i], perm[j] = perm[j].clone(), perm[i].clone()
    assert (perm != torch.arange(n)).all(), "仍有不动点"
    return perm


# 键一律用 ASCII —— 它们会原样进 eval.json，中文键在跨平台读写时踩过坑
# （Windows 默认 GBK 写出的文件，Linux 按 UTF-8 读直接是乱码）。中文只用于显示。
PAIRING_LABELS = {
    "A": "逐图（本方案）",
    "B": "通用（δ 的平均）",
    "C": "错配（打乱对应）",
}


def pairings(deltas: torch.Tensor, seed: int = 0) -> dict[str, torch.Tensor]:
    """构造 A/B/C 三组扰动。B 的均值在整数域上重新量化，与实际部署一致。"""
    mean = deltas.float().mean(dim=0, keepdim=True).round().to(torch.int8)
    return {
        "A": deltas,
        "B": mean.expand_as(deltas),
        "C": deltas[derangement(len(deltas), seed)],
    }


@torch.no_grad()
def attack_metrics(model, normalize, imgs_u8, deltas, device,
                   labels_1k=None, batch_size: int = 64) -> dict[str, float]:
    """一次前向算出全部攻击指标。

    Args:
        labels_1k: (N,) ImageNet-1k 真值标签，-1 表示该图不计入准确率。
            传 None 则只算愚弄率。

    Returns:
        fooling:   top-1 预测改变的比例（dSVA 的口径，不需要标签）
        clean_acc: 干净图的 top-1 准确率
        adv_acc:   对抗图的 top-1 准确率
        asr:       1 − adv_acc，对抗样本被分错的比例（RAE 这条线的口径）
        asr_cond:  在「干净图本来分对」的子集上，被攻击成功的比例
    """
    changed = total = 0
    clean_ok = adv_ok = valid = cond_ok = 0
    for i in range(0, len(imgs_u8), batch_size):
        x = imgs_u8[i:i + batch_size].to(device).float() / 255.0
        d = deltas[i:i + batch_size].to(device).float() / 255.0
        adv = torch.clamp(x + d, 0.0, 1.0)
        p_clean = model(normalize(x)).argmax(1)
        p_adv = model(normalize(adv)).argmax(1)
        changed += (p_clean != p_adv).sum().item()
        total += len(x)

        if labels_1k is not None:
            y = labels_1k[i:i + batch_size].to(device)
            m = y >= 0                                  # 排除没映射上的类别
            c_ok, a_ok = (p_clean == y) & m, (p_adv == y) & m
            clean_ok += c_ok.sum().item()
            adv_ok += a_ok.sum().item()
            cond_ok += (c_ok & ~a_ok).sum().item()      # 本来对、被打错
            valid += m.sum().item()

    out = {"fooling": changed / max(total, 1)}
    if labels_1k is not None and valid:
        out |= {
            "clean_acc": clean_ok / valid,
            "adv_acc": adv_ok / valid,
            "asr": 1.0 - adv_ok / valid,
            "asr_cond": cond_ok / max(clean_ok, 1),
        }
    return out


@torch.no_grad()
def fooling_rate(model, normalize, imgs_u8, deltas, device, batch_size: int = 64) -> float:
    """只要愚弄率时的简写。"""
    return attack_metrics(model, normalize, imgs_u8, deltas, device,
                          None, batch_size)["fooling"]


REVERSIBILITY_LABELS = {
    "anchors_intact": "锚点未被改动",
    "seed_readback": "种子可从 x_p 读回",
    "error_from_overflow_only": "误差全部来自溢出",
    "overflow_ratio": "溢出像素占比",
    "recovery_error_ratio": "恢复错误像素占比",
    "recovery_psnr": "恢复 PSNR",
    "protected_psnr": "受保护图 PSNR",
}


def reversibility(imgs_u8: torch.Tensor, deltas: torch.Tensor, scheme) -> dict[str, float]:
    """端到端可逆性：保护 → 恢复 → 与原图逐位比对。

    这是真正的验收 —— 走的是 uint8 整数通路，包含量化和截断，和实际部署一致。

    键名见 `REVERSIBILITY_LABELS`：前两个是 bool，后面是数值。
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
        "anchors_intact": bool(np.array_equal(x[:, :, ys, xs], xp[:, :, ys, xs])),
        "seed_readback": bool(np.array_equal(
            scheme.seed(x / 255.0), scheme.seed(xp / 255.0))),
        "error_from_overflow_only": bool(wrong == overflow),
        "overflow_ratio": overflow / x.size,
        "recovery_error_ratio": wrong / x.size,
        "recovery_psnr": psnr(xr, x),     # 目标：越高越好，∞ 表示逐位无损
        "protected_psnr": psnr(xp, x),    # 隐蔽性：ε 定死后这个数基本是固定的
    }


def load_target(name: str, device):
    """从 timm 加载目标模型 + 它自己的归一化。各模型的均值方差不同，不能混用。"""
    import timm
    import torchvision.transforms as T

    model = timm.create_model(name, pretrained=True).eval().to(device)
    cfg = timm.data.resolve_data_config(model.pretrained_cfg)
    return model, T.Normalize(mean=cfg["mean"], std=cfg["std"])
