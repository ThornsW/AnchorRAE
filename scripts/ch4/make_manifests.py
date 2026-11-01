"""生成并冻结第四章评估用的样本清单（写入 config/ch4/，随仓库提交）。

    python scripts/ch4/make_manifests.py            # 首次生成；已有清单则逐字核对
    python scripts/ch4/make_manifests.py --force    # 覆盖（只在确认要换样本时用）

- ImageNet-100：validation 13,000 张里取 10,000 张，选图与顺序复现历史评估
  （`create_dataloader(shuffle=True, seed=0)` 的前 10,000 张），见 `protocol.legacy_eval_order`
- Caltech-256：`data/caltech256/eval` 的全部 10,240 张（256 类 × 40），ImageFolder 顺序；
  另写一份训练集清单留档

已有清单时不覆盖，只核对重新生成的内容是否逐字相同 —— 不同就说明数据版本或目录
变了，必须先查清楚，否则新旧结果不是同一批图。
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from protocol import (MANIFEST_DIR, imagefolder_entries, legacy_eval_order,  # noqa: E402
                      read_manifest, write_manifest)

IN100_VAL = "data/imagenet100/validation"
C256_EVAL = "data/caltech256/eval"
C256_TRAIN = "data/caltech256/train"


def build() -> dict[str, tuple[str, list]]:
    out = {}
    if (ROOT / IN100_VAL).is_dir():
        entries = imagefolder_entries(ROOT / IN100_VAL)
        if len(entries) != 13000:
            raise SystemExit(f"ImageNet-100 validation 应有 13,000 张，实际 {len(entries)}")
        order = legacy_eval_order(len(entries), seed=0)[:10000]
        out["imagenet100_eval.txt"] = (IN100_VAL, [entries[i] for i in order])
    if (ROOT / C256_EVAL).is_dir():
        entries = imagefolder_entries(ROOT / C256_EVAL)
        if len(entries) != 10240:
            raise SystemExit(f"Caltech-256 评估集应有 10,240 张，实际 {len(entries)}")
        out["caltech256_eval.txt"] = (C256_EVAL, entries)
        out["caltech256_train.txt"] = (C256_TRAIN, imagefolder_entries(ROOT / C256_TRAIN))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    built = build()
    if not built:
        raise SystemExit("没找到数据目录，先准备 ImageNet-100 / Caltech-256")
    tmp = MANIFEST_DIR / ".check"
    for name, (root, entries) in built.items():
        path = MANIFEST_DIR / name
        if path.exists() and not args.force:
            sha = write_manifest(tmp, root, entries)
            old = read_manifest(path)[2]
            tmp.unlink()
            status = "一致 ✅" if sha == old else "不一致 ❌"
            print(f"{name:24s} {len(entries):6d} 张  与已有清单{status}")
            if sha != old:
                raise SystemExit("重新生成的清单与仓库中的不同，停止。确认要换样本时用 --force")
        else:
            sha = write_manifest(path, root, entries)
            print(f"{name:24s} {len(entries):6d} 张  已写入  sha256 {sha[:16]}…")


if __name__ == "__main__":
    main()
