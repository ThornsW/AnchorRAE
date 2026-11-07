"""第四章 IV-B 的真实恢复链路，以及保护图 / 恢复图的像素统计。

旧 `evaluation.reversibility` 拿**原扰动**去减，只证明了「δ 对得上就能恢复」，没证明
接收方真的算得出同一个 δ。这里走完整部署路径：

    保护端：x → 种子 → δ → x_p = clip(x + δ) → 存成 PNG
    接收端：读 PNG → 从 x_p 取锚点 → 重跑生成器 → δ' → x_r = x_p − δ'

接收端只碰 PNG 和生成器，原图和原扰动只在最后核验时用：

- δ' 与 δ 逐值相同（读回的 8 位图不能让它翻 1）
- 恢复错误的位置与保护时被截断的位置**逐元素**相同，截断之外误差为 0

**两端都逐张生成（批大小 1）。** GPU 上换批大小，cuDNN 选的卷积算法不同，浮点结果有
极小差别，少数值落在取整边界另一侧。实测保护端 64 张一批、接收端 7 张一批时，ImageNet-100
的 10,000 张图里有 2,345 个值对不上（约 1.5×10⁻⁶）；两端批大小相同时为 0。

调用前先 `protocol.fp32_mode()`：cuDNN 卷积默认走 TF32，δ 会在取整边界附近翻。
"""

import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anchor import recover

CHUNK = 256          # 逐块处理，10,000 张图一次性转 int32 要 6 GB 以上


@torch.no_grad()
def deltas_from_u8(generator, scheme, x_u8: torch.Tensor, device,
                   batch_size: int = 64) -> torch.Tensor:
    """8 位图 → 整数扰动 (N,3,H,W) int8，锚点处为 0。保护端与接收端共用这一个函数。

    种子按实现约定从 8 位图读、`/255` 转浮点（与训练时 ToTensor 的结果逐位相同）。
    """
    assert not generator.training, "必须在 eval() 模式下生成 δ（Dropout）"
    index = scheme.torch_indices(device)
    mask = scheme.torch_mask(device)
    eps_int = int(round(generator.eps * 255))
    by_image = getattr(generator, "input_mode", "seed") == "image"

    out = []
    for i in range(0, len(x_u8), batch_size):
        x = x_u8[i:i + batch_size].to(device).float() / 255.0
        z = x if by_image else scheme.seed(x, index=index)
        d = generator(z) * mask
        out.append(torch.clamp(torch.round(d * 255.0), -eps_int, eps_int).to(torch.int8).cpu())
    return torch.cat(out)


def apply_delta(x_u8: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x_p = clip(x + δ, 0, 255)，uint8。d 可以是 (1,3,H,W) 广播。"""
    return torch.clamp(x_u8.to(torch.int16) + d.to(torch.int16), 0, 255).to(torch.uint8)


# ---------------------------------------------------------------- 像素统计

def _psnr(mse: float) -> float:
    return math.inf if mse <= 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def summarize_mse(per_image_mse: np.ndarray, prefix: str) -> dict:
    """由逐图 MSE 给出三种 PSNR 汇总。

    - `psnr`：全部像素合并成一个 MSE 再算（不会因为个别图逐位无损而变成 ∞）
    - `psnr_image_mean`：逐图 PSNR 的均值，只在**有误差**的图上取（无损图是 ∞）
    - `psnr_image_median`：逐图 PSNR 的中位数，无损图按 ∞ 参与排序
    """
    per_psnr = np.array([_psnr(m) for m in per_image_mse])
    finite = per_psnr[np.isfinite(per_psnr)]
    return {
        f"{prefix}mse": float(per_image_mse.mean()),
        f"{prefix}psnr": _psnr(float(per_image_mse.mean())),
        f"{prefix}psnr_image_mean": float(finite.mean()) if len(finite) else math.inf,
        f"{prefix}psnr_image_median": float(np.median(per_psnr)),
    }


def pixel_stats(x_u8: torch.Tensor, d: torch.Tensor, index: torch.Tensor | None = None):
    """保护图相对原图的统计。返回 (汇总 dict, 逐图 MSE)。

    Args:
        d: 整数扰动 (N,3,H,W) 或 (1,3,H,W)；`index` 不为 None 时第 i 张图配 d[index[i]]（C 组）。

    `delta_rms` 是**截断前** δ 的 RMS（[0,1] 尺度），`clip_ratio` 是 x+δ 落到 [0,255]
    之外、被截断的元素占比。
    """
    n = len(x_u8)
    mse = np.empty(n)
    sq, clipped, total = 0.0, 0, 0
    for i in range(0, n, CHUNK):
        x = x_u8[i:i + CHUNK].to(torch.int16)
        if d.shape[0] == 1:
            dd = d.to(torch.int16)
        else:
            dd = d[index[i:i + CHUNK]] if index is not None else d[i:i + CHUNK]
            dd = dd.to(torch.int16)
        raw = x + dd
        xp = raw.clamp(0, 255)
        err = (xp - x).float()
        mse[i:i + len(x)] = err.pow(2).flatten(1).mean(1).numpy()
        dd_full = dd.expand_as(x).float()
        sq += float(dd_full.pow(2).sum())
        clipped += int(((raw < 0) | (raw > 255)).sum())
        total += x.numel()
    out = summarize_mse(mse, "protected_")
    out["delta_rms"] = math.sqrt(sq / total) / 255.0
    out["clip_ratio"] = clipped / total
    return out, mse


def image_pair_stats(x_u8: torch.Tensor, y_u8: torch.Tensor, prefix: str):
    """任意两组 8 位图之间的统计（SRAE 的保护图 / 恢复图）。返回 (汇总, 逐图 MSE, 逐图错误元素数)。"""
    n = len(x_u8)
    mse, wrong = np.empty(n), np.empty(n, dtype=np.int64)
    for i in range(0, n, CHUNK):
        e = (y_u8[i:i + CHUNK].to(torch.int16) - x_u8[i:i + CHUNK].to(torch.int16))
        mse[i:i + len(e)] = e.float().pow(2).flatten(1).mean(1).numpy()
        wrong[i:i + len(e)] = (e != 0).flatten(1).sum(1).numpy()
    return summarize_mse(mse, prefix), mse, wrong


def recovery_summary(x_u8: torch.Tensor, xr_u8: torch.Tensor) -> tuple[dict, np.ndarray, np.ndarray]:
    """恢复图相对原图：PSNR 三种汇总 + 逐值精确率 + 整图完全恢复比例。"""
    out, mse, wrong = image_pair_stats(x_u8, xr_u8, "recovery_")
    per_image = x_u8[0].numel()
    out["exact_value_ratio"] = 1.0 - wrong.sum() / (per_image * len(x_u8))
    out["exact_image_ratio"] = float((wrong == 0).mean())
    return out, mse, wrong


# ---------------------------------------------------------------- PNG 往返

def _save(args):
    path, arr = args
    Image.fromarray(arr).save(path, format="PNG", compress_level=1)


def png_roundtrip(xp_u8: torch.Tensor, workdir: Path, keep: int = 8,
                  keep_dir: Path | None = None, workers: int = 8) -> torch.Tensor:
    """写成 PNG 再读回来 —— 接收端拿到的就是这些文件。用完删掉，只留前 `keep` 张作样例。"""
    workdir = Path(workdir)
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    paths = [workdir / f"{i:06d}.png" for i in range(len(xp_u8))]
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(xp_u8), CHUNK):
            arrs = xp_u8[i:i + CHUNK].permute(0, 2, 3, 1).contiguous().numpy()
            list(ex.map(_save, zip(paths[i:i + CHUNK], arrs)))

    def _load(p):
        with Image.open(p) as im:            # 及时关闭文件，Windows 上未关闭的文件删不掉
            return np.asarray(im.convert("RGB")).transpose(2, 0, 1).copy()

    with ThreadPoolExecutor(workers) as ex:
        back = torch.from_numpy(np.stack(list(ex.map(_load, paths))))

    if keep_dir is not None and keep > 0:
        keep_dir = Path(keep_dir)
        keep_dir.mkdir(parents=True, exist_ok=True)
        for p in paths[:keep]:
            shutil.copy2(p, keep_dir / p.name)
    shutil.rmtree(workdir)
    return back


# ---------------------------------------------------------------- AnchorRAE 完整链路

@torch.no_grad()
def anchor_recovery(generator, scheme, x_u8: torch.Tensor, d: torch.Tensor, device,
                    workdir: Path, batch_size: int = 1, keep_dir: Path | None = None):
    """保护 → PNG → 读回 → 只从受保护图重生成 δ → 恢复 → 核验。

    Args:
        x_u8: 原图。**只用于造保护图和最后核验**，恢复本身不碰它。
        d: 保护端生成的整数扰动。**只用于核验**。
        batch_size: 接收端重生成的批大小，与保护端相同才能逐位一致（默认两端都是 1）。

    Returns:
        (汇总 dict, 恢复图 uint8, 逐图 MSE)
    """
    xp = torch.cat([apply_delta(x_u8[i:i + CHUNK], d[i:i + CHUNK])
                    for i in range(0, len(x_u8), CHUNK)])
    xp_back = png_roundtrip(xp, workdir, keep_dir=keep_dir)
    png_lossless = bool(torch.equal(xp_back, xp))
    del xp

    # ---- 接收端：只用 xp_back 和生成器 ----
    d_regen = deltas_from_u8(generator, scheme, xp_back, device, batch_size)
    mask = scheme.mask
    xr = torch.cat([torch.from_numpy(recover(xp_back[i:i + CHUNK].numpy(),
                                             d_regen[i:i + CHUNK].numpy().astype(np.int32), mask))
                    for i in range(0, len(xp_back), CHUNK)])

    # ---- 核验：此时才用原图和原扰动 ----
    delta_mismatch = int((d_regen != d).sum())
    pos_mismatch, err_outside_clip, clip_count = 0, 0, 0
    for i in range(0, len(x_u8), CHUNK):
        x = x_u8[i:i + CHUNK].to(torch.int16)
        raw = x + d[i:i + CHUNK].to(torch.int16)
        clipped = (raw < 0) | (raw > 255)
        err = xr[i:i + CHUNK].to(torch.int16) != x
        pos_mismatch += int((err != clipped).sum())
        err_outside_clip += int((err & ~clipped).sum())
        clip_count += int(clipped.sum())

    out, mse, _ = recovery_summary(x_u8, xr)
    out |= {
        "png_lossless": png_lossless,
        "regen_batch_size": batch_size,
        "delta_mismatch": delta_mismatch,
        "error_positions_equal_clip_positions": pos_mismatch == 0,
        "error_position_mismatch": pos_mismatch,
        "error_outside_clip": err_outside_clip,
        "clip_ratio": clip_count / x_u8.numel(),
    }
    out["verified"] = (png_lossless and delta_mismatch == 0 and pos_mismatch == 0
                       and err_outside_clip == 0)
    return out, xr, mse
