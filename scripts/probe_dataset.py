"""统计数据集的截断风险 —— 决定「无损」还是「近无损」的第一步。

x_p = x + delta 在 8 位整数图像上，靠近 0 或 255 的像素会溢出被截断，
截断后减去 delta 回不到原值。本脚本量化这个风险有多大。

用法:
    python scripts/probe_dataset.py <图片目录> [--eps 10] [--size 224] [--limit N]
    python scripts/probe_dataset.py --cifar <cifar-10-batches-py 目录> [--eps 10]

只依赖 numpy + PIL，本地 DL env 可跑（不需要 torch）。
"""
import argparse
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def report(low, high, eps, n_label):
    low, high = np.asarray(low), np.asarray(high)
    risk = low + high
    print(f"\n--- ε = {eps}/255 ---")
    print(f"暗部像素 v<{eps:<3d}     : 均值 {low.mean()*100:6.2f}%  "
          f"中位数 {np.median(low)*100:6.2f}%  P95 {np.percentile(low, 95)*100:6.2f}%")
    print(f"亮部像素 v>{255-eps:<3d}    : 均值 {high.mean()*100:6.2f}%  "
          f"中位数 {np.median(high)*100:6.2f}%  P95 {np.percentile(high, 95)*100:6.2f}%")
    print(f"截断候选像素合计    : 均值 {risk.mean()*100:6.2f}%  "
          f"中位数 {np.median(risk)*100:6.2f}%  P95 {np.percentile(risk, 95)*100:6.2f}%")
    print(f"完全无截断风险的图  : {(risk == 0).sum()}/{n_label} ({(risk == 0).mean()*100:.1f}%)")

    # delta 逐像素符号随机时，期望约一半候选像素真的溢出；
    # 每个溢出像素按损失满 eps 计（上界），所以 PSNR 是下界。
    f_exp = risk.mean() / 2
    if f_exp > 0:
        mse_ub = f_exp * (eps / 255) ** 2
        print(f"\n期望溢出率 f ≈ {f_exp*100:.2f}%")
        print(f"→ 恢复 PSNR 下界 ≈ {10*np.log10(1/mse_ub):.1f} dB（最坏估计，实际更高）")
    else:
        print("\n无截断风险，可以做到 bit-exact 无损恢复。")


def probe_dir(root: Path, eps: int, size: int, limit: int | None):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)
    if limit:
        files = files[:limit]
    if not files:
        raise SystemExit(f"{root} 下没有找到图片")

    modes, sides, small = Counter(), [], 0
    low, high = [], []
    for p in files:
        im = Image.open(p)
        modes[im.mode] += 1
        w, h = im.size
        sides.append(min(w, h))
        small += min(w, h) < size
        a = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)
        low.append((a < eps).mean())
        high.append((a > 255 - eps).mean())

    print(f"图片总数            : {len(files)}")
    print(f"色彩模式            : {dict(modes)}")
    print(f"短边 < {size} 的图    : {small} ({small/len(files)*100:.1f}%)  "
          f"← 这些图会被上采样，高频是插值出来的")
    print(f"短边 中位数/最小    : {int(np.median(sides))} / {min(sides)}")
    report(low, high, eps, len(files))


def probe_cifar(root: Path, eps: int):
    arrs = []
    for f in sorted(root.glob("data_batch_*")):
        with open(f, "rb") as fh:
            arrs.append(pickle.load(fh, encoding="bytes")[b"data"])
    if not arrs:
        raise SystemExit(f"{root} 下没有找到 data_batch_*")
    a = np.concatenate(arrs).reshape(-1, 3, 32, 32).astype(np.uint8)
    print(f"图片总数            : {len(a)}  (32×32 原生，未 resize)")
    flat = a.reshape(len(a), -1)
    report((flat < eps).mean(1), (flat > 255 - eps).mean(1), eps, len(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="图片目录，或 cifar-10-batches-py 目录")
    ap.add_argument("--cifar", action="store_true", help="按 CIFAR-10 python batches 格式读取")
    ap.add_argument("--eps", type=int, default=10, help="8 位尺度上的扰动上界，默认 10")
    ap.add_argument("--size", type=int, default=224, help="resize 目标边长，默认 224")
    ap.add_argument("--limit", type=int, default=None, help="只看前 N 张（快速试跑）")
    args = ap.parse_args()

    print(f"数据集: {args.root}")
    if args.cifar:
        probe_cifar(args.root, args.eps)
    else:
        probe_dir(args.root, args.eps, args.size, args.limit)


if __name__ == "__main__":
    main()
