"""量锚点种子的多样性 —— 决定 m 取多大的依据。

锚点种子 z 是生成器的唯一输入。如果不同图片的种子分不开，生成器就不可能
产生逐图不同的扰动，B 方案的价值直接归零。本脚本回答两个问题：

1. 单张图的种子内部有没有对比度（全白背景图会不会塌成一片）
2. 不同图片的种子彼此离得够不够远

注意：本脚本只测「输入信息量够不够」。生成器实际会不会利用这些差异是训练侧
的事（靠 L_key 逼，靠 δ 分解指标监控），这里管不着。

用法:
    python scripts/probe_seed.py <图片目录> [--patches 32 16 8] [--limit N]

密钥派生复用 src/anchor.py，不重复实现。只依赖 numpy + PIL，本地 DL env 可跑。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from anchor import derive_anchors  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}



def nearest_neighbor_rms(flat: np.ndarray, chunk: int = 512) -> np.ndarray:
    """每行到其他行的最小 RMS 距离，分块算以免开出巨大矩阵。"""
    sq = (flat**2).sum(1)
    out = np.empty(len(flat), dtype=np.float64)
    for i in range(0, len(flat), chunk):
        j = min(i + chunk, len(flat))
        d2 = np.maximum(sq[i:j, None] + sq[None, :] - 2 * flat[i:j] @ flat.T, 0)
        d2[np.arange(j - i), np.arange(i, j)] = np.inf  # 排除自己
        out[i:j] = np.sqrt(d2.min(1) / flat.shape[1])
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root", type=Path, help="图片目录")
    ap.add_argument("--patches", type=int, nargs="+", default=[32, 16, 8],
                    help="要对比的分块边长，默认 32 16 8")
    ap.add_argument("--size", type=int, default=224, help="resize 目标边长，默认 224")
    ap.add_argument("--key", type=str, default="42" * 32, help="密钥（十六进制）")
    ap.add_argument("--limit", type=int, default=5000,
                    help="最多用多少张图，默认 5000（两两距离是 O(N²)）")
    args = ap.parse_args()

    key = bytes.fromhex(args.key)
    for p in args.patches:
        if args.size % p:
            raise SystemExit(f"--size {args.size} 不能被分块边长 {p} 整除")

    files = sorted(f for f in args.root.rglob("*") if f.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"{args.root} 下没有找到图片")
    if len(files) > args.limit:
        idx = np.linspace(0, len(files) - 1, args.limit).astype(int)
        files = [files[i] for i in idx]
        print(f"图片数超过 --limit，均匀抽取 {len(files)} 张")

    coords = {p: derive_anchors(key, args.size // p, p) for p in args.patches}
    seeds = {p: [] for p in args.patches}
    bright = []

    # 流式处理：取完种子就丢掉图像，内存不随数据集大小增长
    for f in files:
        a = np.asarray(
            Image.open(f).convert("RGB").resize((args.size, args.size), Image.BICUBIC),
            dtype=np.uint8,
        )
        bright.append((a > 245).mean())
        for p, c in coords.items():
            seeds[p].append(a[c[:, 0], c[:, 1], :])

    bright = np.array(bright)
    print(f"\n数据集: {args.root}")
    print(f"图片数: {len(files)}   尺寸: {args.size}×{args.size}")

    for p in args.patches:
        grid, m = args.size // p, (args.size // p) ** 2
        flat = np.stack(seeds[p]).reshape(len(files), -1).astype(np.float32) / 255.0
        inner = flat.std(1)
        nn = nearest_neighbor_rms(flat)

        print(f"\n===== 分块 {p}×{p} → 种子 {grid}×{grid}，m = {m} "
              f"（占全图 {m / args.size**2 * 100:.2f}%）=====")
        print(f"种子内部 std      : 中位数 {np.median(inner):.4f}  "
              f"P05 {np.percentile(inner, 5):.4f}  最小 {inner.min():.4f}")
        print(f"最近邻种子 RMS 距 : 中位数 {np.median(nn):.4f}  "
              f"P05 {np.percentile(nn, 5):.4f}  最小 {nn.min():.4f}")
        for t in (0.02, 0.05):
            print(f"  最近邻 < {t:.2f} (≈{t * 255:.0f}/255) 的图: "
                  f"{(nn < t).sum()}/{len(nn)} ({(nn < t).mean() * 100:.1f}%)")

        # 白底图是不是更容易撞车
        hi = bright > np.percentile(bright, 90)
        print(f"亮部最多的 10% 图 : 最近邻距中位数 {np.median(nn[hi]):.4f}"
              f"（其余 {np.median(nn[~hi]):.4f}）")


if __name__ == "__main__":
    main()
