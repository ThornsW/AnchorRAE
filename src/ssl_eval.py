"""自监督编码器评估线：打「表征」，不打分类器。

## 为什么要有这条线

我们声称的威胁模型是「保护无标注数据集」—— 攻击者偷走数据去**学表征**。
那么该被破坏的就是表征。但 `evaluate.py` 打的是 ImageNet-1k 有监督分类器，
这是迁移攻击的评估方式，和威胁模型对不上。这条线补上这个缺口，
也让我们能跟 RAEncoder / SRAE 在同一块地盘上说话。

## 保持黑盒

代理是 **DINO / MAE 的 ViT-B/16**；这里的目标是 **ResNet50**，四种不同的自监督方法。
架构不同、训练方法不同、权重不同。**不要把代理本身加进来当目标** —— 那就成了白盒，
正是我们批评 RAEncoder 的地方。

## 指标：kNN 分类准确率的跌幅

自监督编码器没有分类头，不能直接算 top-1。标准做法是拿特征做 kNN：

- **底库**：干净图的特征 + 数据集自己的标签（ImageFolder 的 0–99，**不需要映射到
  ImageNet-1k**，所以没有类别对不上的问题）
- **查询**：受保护图的特征
- 查询时**排除自己那一条**，否则每张受保护图都会匹配到它自己的干净版本

投票用 DINO 官方 kNN 的写法：相似度过 `exp(sim/T)` 加权，T = 0.07。

另外报一个 `cos` —— 干净特征和受保护特征的余弦相似度。它比准确率更直接：
表征到底被推开了多少。
"""

import os

import torch
import torch.nn as nn

from dsva_utils import get_logger, progress

log = get_logger(__name__)

# 全部是 ImageNet-1k 上自监督预训练的 ResNet50。四种方法覆盖了对比学习
# （MoCo 系）、聚类（SwAV）、冗余消除（Barlow Twins）、方差-不变-协方差（VICReg）
SSL_ENCODERS = {
    "dino_resnet50":   ("facebookresearch/dino:main",        "dino_resnet50"),
    "swav_resnet50":   ("facebookresearch/swav:main",        "resnet50"),
    "barlow_resnet50": ("facebookresearch/barlowtwins:main", "resnet50"),
    "vicreg_resnet50": ("facebookresearch/vicreg:main",      "resnet50"),
}

# 四个编码器都用 ImageNet 统计量，与训练时一致
SSL_MEAN = (0.485, 0.456, 0.406)
SSL_STD = (0.229, 0.224, 0.225)


def load_ssl_encoder(name: str, device):
    """加载自监督编码器，返回 (模型, 归一化)。

    两处坑：

    1. **缓存文件名撞车。** barlowtwins 和 vicreg 的权重文件**都叫 `resnet50.pth`**，
       而 torch.hub 按 URL 的文件名存缓存。共用缓存目录时，后加载的那个发现文件
       已存在就直接复用 —— **静默地变成同一套权重**，实测两者逐位相同。
       所以每个编码器给一个独立的 hub 目录。
    2. swav 和 barlowtwins 的 hub 模型带着官方线性探针的 1000 类头，要剥掉 ——
       我们要的是 backbone 的 2048 维特征，四个编码器才对得齐。
    """
    import torchvision.transforms as T

    repo, entry = SSL_ENCODERS[name]
    base = torch.hub.get_dir()
    torch.hub.set_dir(os.path.join(base, "anchorrae_ssl", name))
    try:
        model = torch.hub.load(repo, entry, verbose=False)
    finally:
        torch.hub.set_dir(base)                   # 无论成败都还原，避免污染别处

    if isinstance(getattr(model, "fc", None), nn.Linear):
        model.fc = nn.Identity()
    return model.eval().to(device), T.Normalize(mean=SSL_MEAN, std=SSL_STD)


def _fingerprint(model: nn.Module) -> tuple:
    """取首层权重的前若干个数当指纹，用来发现「两个编码器其实是同一套权重」。"""
    w = next(model.parameters()).detach().flatten()[:16]
    return tuple(round(v, 7) for v in w.tolist())


@torch.no_grad()
def encode(model, normalize, imgs_u8, deltas, device, batch_size: int = 64):
    """提特征并 L2 归一化。deltas 传 None 就是干净图。

    Returns:
        (N, 2048) 的单位向量，放在 CPU 上。
    """
    out = []
    for i in range(0, len(imgs_u8), batch_size):
        x = imgs_u8[i:i + batch_size].to(device).float() / 255.0
        if deltas is not None:
            d = deltas[i:i + batch_size].to(device).float() / 255.0
            x = torch.clamp(x + d, 0.0, 1.0)
        f = model(normalize(x))
        f = f[0] if isinstance(f, (tuple, list)) else f
        out.append(torch.nn.functional.normalize(f.flatten(1), dim=1).cpu())
    return torch.cat(out)


@torch.no_grad()
def knn_predict(bank: torch.Tensor, labels: torch.Tensor, query: torch.Tensor,
                num_classes: int, k: int = 20, temperature: float = 0.07,
                exclude_self: bool = True) -> torch.Tensor:
    """用干净图底库给查询特征做 kNN 分类，返回逐样本的预测类别。

    Args:
        bank: (N, D) 干净图特征，已 L2 归一化。
        labels: (N,) 底库标签。
        query: (N, D) 待分类的特征，与 bank 一一对应（第 i 条是第 i 张图）。
        exclude_self: 屏蔽对角线。**必须开** —— 不然每张受保护图都会先匹配到
            它自己的干净版本，测出来永远接近满分。

    ⚠️ 底库越瘦，干净准确率越低，和攻击强度无关。2000 张图分 100 类时每类只有
    20 张，而 k = 20 —— 相当于小样本设定，干净准确率约 70%。想让基线接近这些
    编码器的真实水平，把 `--num-images` 开大（validation 有 13,000 张）。
    """
    sim = query @ bank.t()                        # 都是单位向量，点积就是余弦
    if exclude_self:
        if sim.shape[0] != sim.shape[1]:
            raise ValueError(f"exclude_self 要求底库和查询一一对应，收到 {sim.shape}")
        sim.fill_diagonal_(-1e4)

    k = min(k, sim.shape[1] - 1)
    top_sim, top_idx = sim.topk(k, dim=1)
    weights = (top_sim / temperature).exp()       # DINO 官方 kNN 的加权方式

    votes = torch.zeros(len(query), num_classes)
    votes.scatter_add_(1, labels[top_idx], weights)
    return votes.argmax(1)


def knn_accuracy(bank, labels, query, num_classes, **kw) -> float:
    """top-1 准确率。ASR 就是 1 − 它。"""
    return (knn_predict(bank, labels, query, num_classes, **kw) == labels).float().mean().item()


@torch.no_grad()
def ssl_metrics(model, normalize, imgs_u8, variants: dict, labels: torch.Tensor,
                device, batch_size: int = 64) -> dict:
    """一个编码器上的完整结果。

    Args:
        variants: {"A": deltas, "B": ..., "C": ...}，来自 `evaluation.pairings`。
        labels: ImageFolder 的类别索引，直接用，不需要映射到 ImageNet-1k。

    Returns:
        {"clean_acc": ..., "A": {"acc","asr","asr_cond","cos"}, "B": {...}, "C": {...}}

    三个指标的分工，和 `evaluate.py` 那条线一致：

    - `asr` = 1 − 准确率。**含编码器自己的基础错误**（干净图就错约 30%）
    - `asr_cond` = 干净图**本来判对**的那些图里，被打错的比例。剔除了基础错误，最严格
    - `cos` = 特征被推开了多少。不依赖 kNN 的任何超参
    """
    num_classes = int(labels.max()) + 1
    clean = encode(model, normalize, imgs_u8, None, device, batch_size)

    clean_ok = knn_predict(clean, labels, clean, num_classes) == labels
    out = {"clean_acc": clean_ok.float().mean().item()}
    for name, deltas in variants.items():
        feats = encode(model, normalize, imgs_u8, deltas, device, batch_size)
        ok = knn_predict(clean, labels, feats, num_classes) == labels
        out[name] = {
            "acc": ok.float().mean().item(),
            "asr": 1.0 - ok.float().mean().item(),
            # 本来对、被打错 ÷ 本来对
            "asr_cond": ((clean_ok & ~ok).sum() / clean_ok.sum().clamp_min(1)).item(),
            # 表征被推开了多少 —— 比准确率更直接，也不受 kNN 超参影响
            "cos": (feats * clean).sum(dim=1).mean().item(),
        }
    return out


@torch.no_grad()
def encode_variant(model, normalize, images, deltas, index, device, batch_size: int = 64):
    """`encode` 的通用版：第 i 张图配 deltas[index[i]]（C 组错配），deltas 为 (1,…) 时广播（B 组）。

    数值与 `encode` 逐位相同（同样的 `clamp(x + d/255)`），所以 A 组能复现历史结果。
    `deltas=None` 时直接编码 `images`（SRAE 保护图、恢复图都这样传）。
    """
    out = []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].to(device).float() / 255.0
        if deltas is not None:
            if deltas.shape[0] == 1:
                d = deltas
            elif index is not None:
                d = deltas[index[i:i + batch_size]]
            else:
                d = deltas[i:i + batch_size]
            x = torch.clamp(x + d.to(device).float() / 255.0, 0.0, 1.0)
        f = model(normalize(x))
        f = f[0] if isinstance(f, (tuple, list)) else f
        out.append(torch.nn.functional.normalize(f.flatten(1), dim=1).cpu())
    return torch.cat(out)


def ssl_detailed(images, labels: torch.Tensor, variants: dict, device, targets,
                 batch_size: int = 64) -> tuple[dict, dict]:
    """第四章评估用：每个目标、每组的汇总指标，外加逐图结果。

    Args:
        images: (N,3,H,W) uint8 原图，同时是干净底库的来源。
        variants: {组名: {"images": uint8 张量, "deltas": 整数扰动或 None, "index": 错配索引或 None}}

    Returns:
        (汇总, 逐图)。汇总 = {目标: {"clean_acc", 组名: {"acc","asr","asr_cond","cos"}}}；
        逐图 = {f"{目标}/clean_ok": bool 数组, f"{目标}/{组名}/ok": …, f"{目标}/{组名}/cos": …}
    """
    num_classes = int(labels.max()) + 1
    summary, per_image, seen = {}, {}, {}
    for name in progress(targets, desc="自监督编码器"):
        model, normalize = load_ssl_encoder(name, device)
        fp = _fingerprint(model)
        if fp in seen:
            raise RuntimeError(f"{name} 和 {seen[fp]} 的权重完全相同 —— 多半是 torch.hub 缓存撞车")
        seen[fp] = name

        clean = encode_variant(model, normalize, images, None, None, device, batch_size)
        clean_ok = knn_predict(clean, labels, clean, num_classes) == labels
        res = {"clean_acc": clean_ok.float().mean().item()}
        per_image[f"{name}/clean_ok"] = clean_ok.numpy()
        for vname, v in variants.items():
            feats = encode_variant(model, normalize, v["images"], v.get("deltas"), v.get("index"),
                                   device, batch_size)
            ok = knn_predict(clean, labels, feats, num_classes) == labels
            cos = (feats * clean).sum(dim=1)
            res[vname] = {
                "acc": ok.float().mean().item(),
                "asr": 1.0 - ok.float().mean().item(),
                "asr_cond": ((clean_ok & ~ok).sum() / clean_ok.sum().clamp_min(1)).item(),
                "cos": cos.mean().item(),
            }
            per_image[f"{name}/{vname}/ok"] = ok.numpy()
            per_image[f"{name}/{vname}/cos"] = cos.numpy().astype("float16")
        summary[name] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return summary, per_image


def encode_all(imgs_u8, variants, labels, device, targets, batch_size: int = 64) -> dict:
    """对一组编码器逐个评估。加载失败的跳过，不打断整轮。

    加载后会比对权重指纹：**两个编码器如果是同一套权重就直接报错**。
    这种情况下结果里会出现两列一模一样的数字，看起来完全正常，但实际上目标模型
    少了一个 —— 静默地把实验做错，比崩掉危险得多。
    """
    results, seen = {}, {}
    for name in progress(targets, desc="自监督编码器"):
        try:
            model, normalize = load_ssl_encoder(name, device)
        except Exception as e:
            log.warning(f"{name} 加载失败，跳过：{str(e)[:80]}")
            continue

        fp = _fingerprint(model)
        if fp in seen:
            raise RuntimeError(
                f"{name} 和 {seen[fp]} 的权重完全相同 —— 多半是 torch.hub 缓存撞车。"
                f"删掉 {os.path.join(torch.hub.get_dir(), 'anchorrae_ssl')} 后重试。"
            )
        seen[fp] = name

        results[name] = ssl_metrics(model, normalize, imgs_u8, variants, labels,
                                    device, batch_size)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results
