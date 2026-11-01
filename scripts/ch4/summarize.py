"""汇总第四章结果：读各运行的 `eval_ch4.json`，按章节写 CSV/JSON/Markdown 到 outputs/ch4/。

    python scripts/ch4/summarize.py

统计口径（与实验清单一致）：

- 攻击指标一律是**普通 ASR**（1 − 保护图 kNN 准确率），条件 ASR 只留在 `runs_long.csv`
- 每次运行先对四个 SSL 目标取平均，再跨 3 次训练求均值和样本标准差（n−1）
- C 组先对 5 次置换取平均再算 A−C；置换之间的波动单列，不当作训练重复
- 只汇总清单 sha256 与当前 `config/ch4/` 一致、且不是 `--limit` 调试结果的评估

缺运行的配置照样列出，`n` 显示实际次数，方便看还差什么。
"""

import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jobs import JOBS, MANIFEST  # noqa: E402

RUNS = ROOT / "outputs" / "runs"
OUT = ROOT / "outputs" / "ch4"
TARGETS = ["dino_resnet50", "swav_resnet50", "barlow_resnet50", "vicreg_resnet50"]
DS = {"imagenet100": "in100", "caltech256": "c256"}


def load() -> dict[str, dict]:
    shas = {d: hashlib.sha256((ROOT / m).read_bytes()).hexdigest()
            for d, m in MANIFEST.items() if (ROOT / m).exists()}
    res = {}
    for j in JOBS:
        f = RUNS / j.run_dir / "eval_ch4.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("manifest_sha256") == shas.get(j.dataset) and not r.get("limit"):
            res[j.id] = r
    return res


def run_row(j, r) -> dict:
    """一次运行一行：四个目标平均后的各项指标。"""
    m = r["ssl_mean"]
    row = {"job": j.id, "group": j.group, "dataset": j.dataset, "seed": j.seed,
           "run_dir": j.run_dir, "clean_err": m["clean_err"],
           "asr_A": m["A"]["asr"], "cos_A": m["A"]["cos"], "shift_A": 1 - m["A"]["cos"]}
    if "C_mean" in m:
        cs = [m[k]["asr"] for k in m if k[:1] == "C" and k[1:].isdigit()]
        row |= {"asr_C": m["C_mean"]["asr"], "A_minus_C": m["A_minus_C"]["asr"],
                "perm_std_C": statistics.stdev(cs) if len(cs) > 1 else math.nan,
                "asr_B": m["B"]["asr"]}
    if "R" in m:
        row["cer_R"] = m["R"]["asr"]
        for t in TARGETS:
            if t in r["ssl"]:
                row[f"cer_{t}"] = r["ssl"][t]["R"]["asr"]
    px = r.get("pixel", {})
    if "A" in px:
        row |= {"psnr_A": px["A"]["protected_psnr"], "mse_A": px["A"]["protected_mse"],
                "delta_rms_A": px["A"]["delta_rms"] * 255, "clip_A": px["A"]["clip_ratio"]}
    cpx = [v for k, v in px.items() if k[:1] == "C" and k[1:].isdigit()]
    if cpx:
        row["psnr_C"] = statistics.fmean(v["protected_psnr"] for v in cpx)
    rec = r.get("recovery")
    if rec:
        row |= {"rec_psnr": rec["recovery_psnr"], "rec_psnr_median": rec["recovery_psnr_image_median"],
                "exact_value": rec["exact_value_ratio"], "exact_image": rec["exact_image_ratio"],
                "rec_verified": rec.get("verified", "")}
    for t in TARGETS:
        if t in r["ssl"]:
            row[f"asr_A_{t}"] = r["ssl"][t]["A"]["asr"]
            row[f"clean_err_{t}"] = 1 - r["ssl"][t]["clean_acc"]
    return row


def agg(rows: list[dict], key: str) -> tuple[float, float, int]:
    v = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)
         and math.isfinite(r[key])]
    if not v:
        return math.nan, math.nan, 0
    return statistics.fmean(v), (statistics.stdev(v) if len(v) > 1 else math.nan), len(v)


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def section(name, spec, by_group, metrics) -> list[dict]:
    """spec: [(行标签 dict, group id)]；每个指标给出 均值 / 标准差 / n。"""
    out = []
    for label, gid in spec:
        rows = by_group.get(gid, [])
        rec = {**label, "group": gid, "n": len(rows)}
        for k in metrics:
            mean, std, _ = agg(rows, k)
            rec[f"{k}_mean"], rec[f"{k}_std"] = mean, std
        out.append(rec)
    return out


def fmt(x, pct=True) -> str:
    if not isinstance(x, (int, float)) or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x * 100:.2f}" if pct else f"{x:.2f}"


def md_table(rows, cols) -> str:
    """cols: [(表头, 键, 是否百分比)]，键可带 _mean/_std 成对显示。"""
    head = "| " + " | ".join(c[0] for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = []
        for _, k, pct in cols:
            if f"{k}_mean" in r:
                m, s = r[f"{k}_mean"], r[f"{k}_std"]
                cells.append(fmt(m, pct) + ("" if isinstance(s, float) and math.isnan(s)
                                            else f" ± {fmt(s, pct)}"))
            else:
                v = r.get(k, "—")
                cells.append(fmt(v, pct) if isinstance(v, float) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return head + body


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = load()
    jobs = {j.id: j for j in JOBS}
    runs = [run_row(jobs[i], r) for i, r in results.items()]
    by_group: dict[str, list[dict]] = {}
    for r in runs:
        by_group.setdefault(r["group"], []).append(r)

    long = []
    for i, r in results.items():
        j = jobs[i]
        for t, tr in r["ssl"].items():
            for v, m in tr.items():
                if v == "clean_acc":
                    long.append({"job": i, "group": j.group, "dataset": j.dataset, "seed": j.seed,
                                 "target": t, "variant": "clean", "acc": m, "asr": 1 - m})
                else:
                    long.append({"job": i, "group": j.group, "dataset": j.dataset, "seed": j.seed,
                                 "target": t, "variant": v, **m})
    write_csv(OUT / "runs_long.csv", long)
    write_csv(OUT / "runs.csv", runs)

    tgt = [f"asr_A_{t}" for t in TARGETS]
    sections = {}
    sections["iv_a1_main"] = section("IV-A-1", [
        ({"dataset": ds, "eps": e, "input": inp}, f"{DS[ds]}-{inp}-e{e}")
        for ds in DS for e in (10, 16) for inp in ("anchor", "image")],
        by_group, ["asr_A", *tgt, "clean_err", "shift_A"])
    sections["iv_a2_pairing"] = section("IV-A-2", [
        ({"dataset": ds, "eps": e}, f"{DS[ds]}-anchor-e{e}") for ds in DS for e in (10, 16)],
        by_group, ["asr_A", "asr_C", "A_minus_C", "perm_std_C", "asr_B", "psnr_A", "psnr_C"])
    sections["iv_b_recovery"] = section("IV-B", [
        ({"dataset": ds, "method": meth}, gid) for ds in DS for meth, gid in (
            ("SRAE", f"srae-{DS[ds]}"), ("AnchorRAE ε=10", f"{DS[ds]}-anchor-e10"),
            ("AnchorRAE ε=16", f"{DS[ds]}-anchor-e16"))],
        by_group, ["psnr_A", "rec_psnr", "rec_psnr_median", "exact_value", "exact_image",
                   "clip_A", "cer_R", *[f"cer_{t}" for t in TARGETS], "clean_err",
                   *[f"clean_err_{t}" for t in TARGETS]])
    m_spec = []
    for e in (10, 16):
        for m, patch in ((196, 16), (784, 8), (3136, 4), (12544, 2)):
            gid = f"in100-anchor-e{e}" if m == 3136 else f"in100-m{m}-e{e}"
            m_spec.append(({"eps": e, "m": m, "frozen_pct": round(100 / patch ** 2, 2)}, gid))
    sections["iv_c1_anchor_count"] = section("IV-C-1", m_spec, by_group,
                                             ["asr_A", "A_minus_C", "psnr_A", "shift_A"])
    sections["iv_c2_proxy"] = section("IV-C-2", [
        ({"proxy": p}, g) for p, g in (("DINO", "in100-dino-e16"), ("MAE", "in100-mae-e16"),
                                       ("DINO+MAE", "in100-anchor-e16"))],
        by_group, ["asr_A", *tgt])
    sections["iv_c3_layers"] = section("IV-C-3", [
        ({"layers": ly}, g) for ly, g in (("6", "in100-L6-e16"), ("8", "in100-L8-e16"),
                                          ("10", "in100-anchor-e16"),
                                          ("6+8+10", "in100-L6-8-10-e16"))],
        by_group, ["asr_A", *tgt])
    sections["iv_c4_budget"] = section("IV-C-4", [
        ({"config": c}, g) for c, g in (("ε=8", "in100-anchor-e8"), ("ε=10", "in100-anchor-e10"),
                                        ("ε=12", "in100-anchor-e12"), ("ε=16", "in100-anchor-e16"),
                                        ("ε=16 硬缩放 28 dB", "in100-psnr28h-e16"),
                                        ("ε=16 软惩罚 28 dB", "in100-psnr28s-e16"))],
        by_group, ["asr_A", "psnr_A", "mse_A", "delta_rms_A", "clip_A", "rec_psnr", "exact_value"])

    for name, rows in sections.items():
        write_csv(OUT / f"{name}.csv", rows)
    (OUT / "summary.json").write_text(json.dumps(sections, indent=1, ensure_ascii=False),
                                      encoding="utf-8")

    unverified = [r["job"] for r in runs if r.get("rec_verified") is False]
    md = ["# 第四章结果汇总（普通 ASR，%；均值 ± 3 次训练标准差）\n",
          f"已汇总 {len(results)}/{len(JOBS)} 个任务。"
          + (f"**恢复核验未通过：{unverified}**" if unverified else "恢复核验全部通过或不适用。") + "\n",
          "## IV-A-1\n", md_table(sections["iv_a1_main"], [
              ("数据集", "dataset", False), ("ε", "eps", False), ("输入", "input", False), ("n", "n", False),
              ("平均 ASR", "asr_A", True), ("DINO", tgt[0], True), ("SwAV", tgt[1], True),
              ("Barlow", tgt[2], True), ("VICReg", tgt[3], True), ("干净错误", "clean_err", True),
              ("特征偏移 1−cos", "shift_A", False)]),
          "\n## IV-A-2\n", md_table(sections["iv_a2_pairing"], [
              ("数据集", "dataset", False), ("ε", "eps", False), ("n", "n", False), ("A", "asr_A", True),
              ("C", "asr_C", True), ("A−C", "A_minus_C", True), ("置换波动", "perm_std_C", True),
              ("B", "asr_B", True), ("PSNR A", "psnr_A", False), ("PSNR C", "psnr_C", False)]),
          "\n## IV-B\n", md_table(sections["iv_b_recovery"], [
              ("数据集", "dataset", False), ("方法", "method", False), ("n", "n", False),
              ("保护 PSNR", "psnr_A", False), ("恢复 PSNR", "rec_psnr", False),
              ("逐值精确率", "exact_value", True), ("整图无损", "exact_image", True),
              ("截断比例", "clip_A", True), ("恢复后 CER", "cer_R", True), ("干净错误", "clean_err", True)]),
          "\n## IV-C-1\n", md_table(sections["iv_c1_anchor_count"], [
              ("ε", "eps", False), ("m", "m", False), ("冻结 %", "frozen_pct", False), ("n", "n", False),
              ("ASR", "asr_A", True), ("A−C", "A_minus_C", True), ("PSNR", "psnr_A", False)]),
          "\n## IV-C-2\n", md_table(sections["iv_c2_proxy"], [
              ("代理", "proxy", False), ("n", "n", False), ("ASR", "asr_A", True)]),
          "\n## IV-C-3\n", md_table(sections["iv_c3_layers"], [
              ("特征层", "layers", False), ("n", "n", False), ("ASR", "asr_A", True)]),
          "\n## IV-C-4\n", md_table(sections["iv_c4_budget"], [
              ("配置", "config", False), ("n", "n", False), ("ASR", "asr_A", True),
              ("实测 PSNR", "psnr_A", False), ("δ RMS（8 位）", "delta_rms_A", False),
              ("截断比例", "clip_A", True), ("恢复 PSNR", "rec_psnr", False)])]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"已汇总 {len(results)}/{len(JOBS)} 个任务 → {OUT}")
    if unverified:
        print(f"⚠ 恢复核验未通过：{unverified}")


if __name__ == "__main__":
    main()
