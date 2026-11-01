"""准备 Caltech-256：下载、去掉 clutter、每类固定留出 40 张作评估。

    python scripts/ch4/prepare_caltech256.py                      # 下载到 data/raw 并划分
    python scripts/ch4/prepare_caltech256.py --tar /path/256_ObjectCategories.tar

划分结果组织成 ImageFolder 结构，`train.py --data data/caltech256/train` 直接可用，
原图只存一份。Linux 上用相对软链接；Windows 上建软链接要管理员权限或开发者模式，
改用硬链接（NTFS 同一分区即可，不占额外空间）：

    data/caltech256/train/<001.ak47>/<001_0001.jpg> -> ../../../raw/256_ObjectCategories/...
    data/caltech256/eval/...

**划分以仓库里的清单为准。** `config/ch4/caltech256_eval.txt` 已存在时按它划分（换机器
结果逐张相同）；不存在时按 `--seed` 每类随机抽 40 张，之后由 `make_manifests.py` 写清单。
类别目录保留 `001.` 这样的前缀，排序后 0..255 与 SRAE 257 类分类器的前 256 类一一对应。
"""

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from protocol import MANIFEST_DIR, read_manifest  # noqa: E402

URL = "https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar"
MD5 = "67b4f42ca05d46448c6bb8ecd2220f6d"           # 与 torchvision.datasets.Caltech256 相同
CLUTTER = "257.clutter"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--out", type=Path, default=ROOT / "data" / "caltech256")
    p.add_argument("--tar", type=Path, default=None, help="已下载的 256_ObjectCategories.tar")
    p.add_argument("--per-class", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def fetch(args) -> Path:
    from torchvision.datasets.utils import download_and_extract_archive, extract_archive

    src = args.raw / "256_ObjectCategories"
    if src.is_dir():
        return src
    args.raw.mkdir(parents=True, exist_ok=True)
    if args.tar:
        extract_archive(str(args.tar), str(args.raw))
    else:
        download_and_extract_archive(URL, str(args.raw), filename="256_ObjectCategories.tar", md5=MD5)
    return src


def link(target: Path, dst: Path) -> None:
    if os.name == "nt":
        os.link(target, dst)
    else:
        os.symlink(os.path.relpath(target, dst.parent), dst)


def main():
    args = parse_args()
    src = fetch(args)
    classes = sorted(d.name for d in src.iterdir() if d.is_dir() and d.name != CLUTTER)
    if len(classes) != 256:
        raise SystemExit(f"去掉 clutter 后应有 256 类，实际 {len(classes)}")

    manifest = MANIFEST_DIR / "caltech256_eval.txt"
    if manifest.exists():
        _, entries, _ = read_manifest(manifest)
        held = {p for p, _ in entries}
        print(f"按已有清单划分：{manifest.name}（{len(held)} 张）")
    else:
        held = set()
        for i, c in enumerate(classes):
            files = sorted(f.name for f in (src / c).iterdir() if f.name.lower().endswith(".jpg"))
            rng = random.Random(args.seed * 1000 + i)
            held |= {f"{c}/{f}" for f in rng.sample(files, args.per_class)}
        print(f"按 seed={args.seed} 每类抽 {args.per_class} 张，共 {len(held)} 张")

    n = {"train": 0, "eval": 0}
    for c in classes:
        for f in sorted(f.name for f in (src / c).iterdir() if f.name.lower().endswith(".jpg")):
            split = "eval" if f"{c}/{f}" in held else "train"
            dst = args.out / split / c / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not (dst.is_symlink() or dst.exists()):
                link(src / c / f, dst)
            n[split] += 1
    print(f"完成：train {n['train']} 张，eval {n['eval']} 张 → {args.out}")
    if n["eval"] != len(held):
        raise SystemExit("清单里有图在原始数据中找不到，请检查数据版本")


if __name__ == "__main__":
    main()
