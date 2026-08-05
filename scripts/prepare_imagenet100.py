"""下载 ImageNet-100 并转成 ImageFolder 结构。

HuggingFace 上的 ImageNet-100 是 parquet 分片，而本项目全部按 ImageFolder 组织
（`anchor_data.py`、`probe_dataset.py`、`probe_seed.py` 都走目录）。这个脚本一次性
转换好，后面不用再碰 parquet。

**数据源选择很关键**：

| 仓库 | 大小 | 短边 | 能不能用 |
|---|---|---|---|
| `ilee0022/ImageNet100` | 16 GB | 中位数 375，仅 5.3% < 224 | ✅ 默认用这个 |
| `clane9/imagenet-100` | 7.8 GB | **全部缩到 160** | ❌ 上采样到 224 后高频全是插值 |
| `basavyr/imagenet-100` | 7.8 GB | 同上，是 clane9 的镜像 | ❌ |

代理模型是 ViT-B/16 @ 224，本方案又依赖高频信息，所以必须用原生分辨率的版本。

注意：`ilee0022/ImageNet100` 的 100 个类与 CMC/solo-learn 那套 ImageNet-100 **不是同一批**，
论文里要写明用的是哪个。

用法：

    pip install pyarrow          # 唯一的额外依赖
    python scripts/prepare_imagenet100.py --out data/imagenet100

    # 磁盘紧张时边转边删 parquet，峰值占用减半
    python scripts/prepare_imagenet100.py --out data/imagenet100 --cleanup

转换后：

    data/imagenet100/train/000_<类名>/000000.jpg ...
    data/imagenet100/validation/...

目录名带三位数字前缀，保证 ImageFolder 的排序与原始 label 一一对应。
"""

import argparse
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files


def safe_name(text: str) -> str:
    """'spiny lobster, langouste, ...' → 'spiny_lobster'"""
    first = text.split(",")[0].strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", first).strip("_") or "unknown"


def convert_shard(path: Path, out_root: Path, class_dirs: dict, counter: list) -> int:
    """把一个 parquet 分片写成图片文件。图像字节原样落盘，不重新编码。"""
    written = 0
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256):   # 逐批读，不把整个分片装进内存
        d = batch.to_pydict()
        for img, label, text in zip(d["image"], d["label"], d["text"]):
            if label not in class_dirs:
                sub = out_root / f"{label:03d}_{safe_name(text)}"
                sub.mkdir(parents=True, exist_ok=True)
                class_dirs[label] = sub
            data = img["bytes"] if isinstance(img, dict) else img
            (class_dirs[label] / f"{counter[0]:07d}.jpg").write_bytes(data)
            counter[0] += 1
            written += 1
    return written


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="ilee0022/ImageNet100", help="HuggingFace 数据集仓库")
    ap.add_argument("--out", type=Path, required=True, help="输出根目录")
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--cleanup", action="store_true",
                    help="每个分片转换完就删掉，峰值磁盘占用减半")
    args = ap.parse_args()

    files = list_repo_files(args.repo, repo_type="dataset")
    parquets = sorted(f for f in files if f.endswith(".parquet"))
    if not parquets:
        raise SystemExit(f"{args.repo} 里没有 parquet 文件")

    for split in args.splits:
        shards = [f for f in parquets if f"/{split}-" in f or f.startswith(f"{split}-")]
        if not shards:
            print(f"⚠ 跳过 {split}：没找到对应分片")
            continue

        out_root = args.out / split
        out_root.mkdir(parents=True, exist_ok=True)
        class_dirs: dict[int, Path] = {}
        counter = [0]

        print(f"\n=== {split}：{len(shards)} 个分片 ===")
        for i, name in enumerate(shards, 1):
            local = Path(hf_hub_download(args.repo, name, repo_type="dataset"))
            n = convert_shard(local, out_root, class_dirs, counter)
            print(f"  [{i}/{len(shards)}] {name}  +{n} 张，累计 {counter[0]}")
            if args.cleanup:
                local.unlink(missing_ok=True)

        print(f"  完成：{counter[0]} 张，{len(class_dirs)} 类 → {out_root}")

    print(f"\n转换完成。接下来：\n"
          f"  python scripts/probe_dataset.py {args.out}/train\n"
          f"  python scripts/probe_seed.py    {args.out}/train --patches 16\n"
          f"  python scripts/train.py --data {args.out}/train --max-steps 300")


if __name__ == "__main__":
    main()
