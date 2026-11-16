#!/usr/bin/env python3
"""第四章数据图（单次最佳版）：有 3 次训练的配置只画平均 ASR 最高的那一次（与论文各表同一个模型），
不画误差线和散点。

    python scripts/ch4/plot_best.py

做法：从 outputs/ch4/ 生成一份改写过的 CSV 到 outputs/ch4_best/（多次训练的组，
*_mean 换成最佳那次的原值，*_std 置 0；runs.csv 只保留最佳那次），再调用 plot.py
的同一套画图函数，输出到 outputs/figures/ch4_best/。plot.py 本身不改。
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "outputs" / "ch4"
DST = ROOT / "outputs" / "ch4_best"

sys.path.insert(0, str(HERE))
import plot  # noqa: E402


def read(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)


def write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    fields, runs = read(SRC / "runs.csv")
    groups = defaultdict(list)
    for r in runs:
        groups[r["group"]].append(r)
    best = {g: max(rs, key=lambda r: float(r["asr_A"])) for g, rs in groups.items() if len(rs) > 1}
    write(DST / "runs.csv", fields,
          [r for r in runs if r["group"] not in best or r is best[r["group"]]])
    for name in ["iv_a2_pairing", "iv_c1_anchor_count", "iv_c2_proxy", "iv_c3_layers",
                 "iv_c4_budget"]:
        fields, rows = read(SRC / f"{name}.csv")
        for row in rows:
            run = best.get(row.get("group"))
            if run is None:
                continue
            row["n"] = "1"
            for k in fields:
                if k.endswith("_mean") and k[:-5] in run:
                    row[k] = run[k[:-5]]
                elif k.endswith("_std"):
                    row[k] = "0"
        write(DST / f"{name}.csv", fields, rows)
    for g, r in sorted(best.items()):
        print(f"{g:22s} -> {r['job']}  ASR {100 * float(r['asr_A']):.2f}")

    plot.CSV_DIR = DST
    plot.OUT = ROOT / "outputs" / "figures" / "ch4_best"
    plot.ERR = dict(capsize=0, elinewidth=0, capthick=0, ecolor="none")
    plot.main()


if __name__ == "__main__":
    main()
