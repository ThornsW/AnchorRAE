#!/usr/bin/env python3
"""第四章数据图：读 summarize.py 写出的 outputs/ch4/*.csv，按实验清单的展示要求画图。

    python scripts/ch4/plot.py

输出到 outputs/figures/ch4/，每张图一份 PDF（矢量，进论文用）和一份 300 dpi PNG。

| 文件 | 章节 | 图型 |
|---|---|---|
| fig_iv_a2_pairing | IV-A-2 | 分组柱状图，两数据集两子图，A/C 对比并标 A−C |
| fig_iv_c1_anchor_count | IV-C-1 | 两个折线子图：m–ASR、m–(A−C)，对数横轴附冻结面积 |
| fig_iv_c2_proxy | IV-C-2 | 柱状图：DINO、MAE、DINO+MAE |
| fig_iv_c3_layers | IV-C-3 | 柱状图：第 6、8、10 层与 6+8+10 |
| fig_iv_c4_budget | IV-C-4 | (a) ε–ASR 折线；(b) 实测 PSNR–ASR 权衡图，叠加硬缩放／软惩罚 |

口径（与实验清单一致）：

- 纵轴一律是普通 ASR（1 − 保护图 kNN 准确率），四个 SSL 目标等权平均
- 误差线 = 3 次训练的样本标准差，只画在有 3 次训练的点上；单次训练的点没有误差线
- 柱状图从 0 起画，有 3 次训练的柱叠加每次训练的点
- PSNR 与 ASR 不共用双纵轴

样式沿用论文现有图（论文/figures/gen_fig06_budget_tradeoff.py）：Times 字体、8 pt、
刻度朝内、单栏宽 3.5 in。
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "outputs" / "ch4"
OUT = ROOT / "outputs" / "figures" / "ch4"

BLUE, ORANGE, GRAY, LIGHT = "#2B6CB0", "#D55E00", "#7A7A7A", "#C9C9C9"
COL = 3.5                                   # IEEE 单栏宽度（英寸）
ERR = dict(capsize=2.0, elinewidth=0.7, capthick=0.7, ecolor="black")


def style() -> None:
    termes = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")   # Times 克隆
    for f in termes.glob("texgyretermes-*.otf"):
        matplotlib.font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
        "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black",
        "legend.framealpha": 1.0, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def read(name: str) -> list[dict]:
    with open(CSV_DIR / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x: str) -> float:
    return float(x) if x not in ("", "nan") else math.nan


def pct(x: str) -> float:
    return 100 * num(x)


def runs_by_group() -> dict[str, list[dict]]:
    g = defaultdict(list)
    for r in read("runs"):
        g[r["group"]].append(r)
    return g


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"→ {OUT / name}.pdf / .png")


def dots(ax, x: float, values: list[float], width: float) -> None:
    """柱上叠加每次训练的点（横向轻微错开，避免重叠）。"""
    if len(values) < 2:
        return
    offs = np.linspace(-width * 0.22, width * 0.22, len(values))
    ax.scatter(x + offs, values, s=5, color="black", zorder=4, linewidths=0)


def bar_ylim(ax) -> None:
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80, 100]))
    ax.yaxis.set_minor_locator(FixedLocator(range(10, 100, 20)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", which="both", top=False)


# ---------------------------------------------------------------- IV-A-2

def fig_pairing(groups) -> None:
    rows = read("iv_a2_pairing")
    clean = {r["dataset"]: pct(r["clean_err"]) for r in read("runs")}
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.15), sharey=True)
    w = 0.25
    for ax, (ds, title) in zip(axes, [("imagenet100", "(a) ImageNet-100"),
                                      ("caltech256", "(b) Caltech-256")]):
        sub = [r for r in rows if r["dataset"] == ds]
        x = np.arange(len(sub))
        for i, r in enumerate(sub):
            a, c, b = pct(r["asr_A_mean"]), pct(r["asr_C_mean"]), pct(r["asr_B_mean"])
            runs = groups[r["group"]]
            ax.bar(i - w, a, w, color=BLUE, edgecolor="black", linewidth=0.5,
                   yerr=pct(r["asr_A_std"]), error_kw=ERR, zorder=2,
                   label="A: own" if i == 0 else None)
            ax.bar(i, c, w, color=LIGHT, edgecolor="black", linewidth=0.5, hatch="////",
                   yerr=pct(r["asr_C_std"]), error_kw=ERR, zorder=2,
                   label="C: deranged" if i == 0 else None)
            ax.bar(i + w, b, w, color="white", edgecolor="black", linewidth=0.5, hatch="....",
                   yerr=pct(r["asr_B_std"]), error_kw=ERR, zorder=2,
                   label="B: mean" if i == 0 else None)
            dots(ax, i - w, [pct(q["asr_A"]) for q in runs], w)
            dots(ax, i, [pct(q["asr_C"]) for q in runs], w)
            dots(ax, i + w, [pct(q["asr_B"]) for q in runs], w)
            top = a + pct(r["asr_A_std"]) + 2.5
            ax.text(i - w / 2, top, rf"$A{{-}}C$={pct(r['A_minus_C_mean']):.1f}", ha="center",
                    va="bottom", fontsize=6.3)
        ax.axhline(clean[ds], color=GRAY, linestyle="--", linewidth=0.7, zorder=1,
                   label="Clean")
        ax.set_xticks(x, [rf"$\epsilon$={int(float(r['eps']))}/255" for r in sub])
        ax.set_xlim(-0.58, len(sub) - 0.42)
        ax.set_title(title, pad=3)
        bar_ylim(ax)
    axes[0].set_ylabel("ASR (%)")
    axes[1].tick_params(axis="y", which="both", labelleft=False)
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0),
                     fontsize=6.5, handlelength=1.2, columnspacing=0.75, borderpad=0.35)
    leg.get_frame().set_linewidth(0.5)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, "fig_iv_a2_pairing")


# ---------------------------------------------------------------- IV-C-1

def fig_anchor_count() -> None:
    rows = read("iv_c1_anchor_count")
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.3), sharex=True)
    ms = sorted({int(r["m"]) for r in rows})
    frozen = {int(r["m"]): num(r["frozen_pct"]) for r in rows}
    for eps, color, marker in [(10, BLUE, "o"), (16, ORANGE, "s")]:
        sub = sorted((r for r in rows if int(float(r["eps"])) == eps), key=lambda r: int(r["m"]))
        m = [int(r["m"]) for r in sub]
        for ax, key in zip(axes, ["asr_A", "A_minus_C"]):
            y = [pct(r[f"{key}_mean"]) for r in sub]
            e = [0 if math.isnan(num(r[f"{key}_std"])) else pct(r[f"{key}_std"]) for r in sub]
            ax.errorbar(m, y, yerr=e, color=color, marker=marker, markersize=4, linewidth=1.2,
                        label=rf"$\epsilon$={eps}/255", zorder=3, **{**ERR, "ecolor": color})
            if key == "asr_A":          # (a) 两条线分得开：ε=16 标上方，ε=10 标下方
                off, ha = ((0, 5), "center") if eps == 16 else ((0, -9), "center")
            else:                       # (b) 两条线交叉：ε=10 标左上，ε=16 标右下
                off, ha = ((-4, 4), "right") if eps == 10 else ((4, -9), "left")
            for mi, yi in zip(m, y):
                ax.annotate(f"{yi:.1f}", (mi, yi), textcoords="offset points",
                            xytext=off, ha=ha, fontsize=6, color=color)
    axes[0].set_ylabel("ASR (%)")
    axes[1].set_ylabel("A$-$C (pp)")
    axes[0].set_ylim(45, 92)
    axes[1].set_ylim(0, 42)
    axes[0].set_title("(a) Attack strength", pad=3)
    axes[1].set_title("(b) Net pairing gain", pad=3)
    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ms))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(ms[0] / 1.6, ms[-1] * 1.6)
    axes[1].set_xticklabels([f"{m}\n({frozen[m]:g}%)" for m in ms])
    axes[1].set_xlabel("Number of anchors $m$ (log scale); frozen area in parentheses")
    leg = axes[1].legend(loc="upper left", handlelength=1.6, borderpad=0.35)
    leg.get_frame().set_linewidth(0.5)
    fig.tight_layout(pad=0.3, h_pad=0.5)
    save(fig, "fig_iv_c1_anchor_count")


# ---------------------------------------------------------------- IV-C-2 / IV-C-3

def fig_bars(csv_name: str, key: str, labels: dict[str, str], ours: str, xlabel: str,
             name: str, groups) -> None:
    rows = read(csv_name)
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    w = 0.55
    for i, r in enumerate(rows):
        y, s = pct(r["asr_A_mean"]), num(r["asr_A_std"])
        highlight = r[key] == ours
        ax.bar(i, y, w, color=BLUE if highlight else LIGHT, edgecolor="black", linewidth=0.5,
               yerr=None if math.isnan(s) else 100 * s, error_kw=ERR, zorder=2)
        dots(ax, i, [pct(q["asr_A"]) for q in groups[r["group"]]], w)
        top = y + (0 if math.isnan(s) else 100 * s) + 2
        ax.text(i, top, f"{y:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(rows)), [labels[r[key]] for r in rows])
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("ASR (%)")
    ax.set_xlabel(xlabel)
    bar_ylim(ax)
    fig.tight_layout(pad=0.3)
    save(fig, name)


# ---------------------------------------------------------------- IV-C-4

def fig_budget() -> None:
    rows = read("iv_c4_budget")
    sweep = [r for r in rows if r["config"] in ("ε=8", "ε=10", "ε=12", "ε=16")]
    hard = next(r for r in rows if "硬缩放" in r["config"])
    soft = next(r for r in rows if "软惩罚" in r["config"])
    eps = [int(r["config"][2:]) for r in sweep]
    asr = [pct(r["asr_A_mean"]) for r in sweep]
    asr_e = [0 if math.isnan(num(r["asr_A_std"])) else pct(r["asr_A_std"]) for r in sweep]
    psnr = [num(r["psnr_A_mean"]) for r in sweep]
    psnr_e = [0 if math.isnan(num(r["psnr_A_std"])) else num(r["psnr_A_std"]) for r in sweep]

    fig, axes = plt.subplots(2, 1, figsize=(COL, 4.0))
    ax = axes[0]
    ax.errorbar(eps, asr, yerr=asr_e, color=BLUE, marker="o", markersize=4, linewidth=1.2,
                zorder=3, **{**ERR, "ecolor": BLUE})
    for e, y in zip(eps, asr):
        ax.annotate(f"{y:.1f}", (e, y), textcoords="offset points", xytext=(-5, 5),
                    ha="right", fontsize=6.5, color=BLUE)
    ax.set_xticks(eps, [f"{e}/255" for e in eps])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(7, 17)
    ax.set_ylim(45, 90)
    ax.set_xlabel(r"Budget $\epsilon$ (no soft penalty)")
    ax.set_ylabel("ASR (%)")
    ax.set_title(r"(a) $\epsilon$ sweep", pad=3)

    ax = axes[1]
    ax.axvline(28, color=GRAY, linestyle=":", linewidth=0.8, zorder=1)
    ax.text(28.08, 47, "28 dB target", rotation=90, va="bottom", ha="left", fontsize=6.5,
            color=GRAY)
    ax.errorbar(psnr, asr, xerr=psnr_e, yerr=asr_e, color=BLUE, marker="o", markersize=4,
                linewidth=1.2, zorder=3, label=r"No penalty, $\epsilon$ = 8–16/255",
                **{**ERR, "ecolor": BLUE})
    for e, x, y in zip(eps, psnr, asr):
        ax.annotate(rf"$\epsilon$={e}", (x, y), textcoords="offset points", xytext=(-4, -4),
                    ha="right", va="top", fontsize=6.5, color=BLUE)
    hx, hy = num(hard["psnr_A_mean"]), pct(hard["asr_A_mean"])
    sx, sy = num(soft["psnr_A_mean"]), pct(soft["asr_A_mean"])
    ax.plot(hx, hy, linestyle="none", marker="s", markersize=4.5, mfc="white", mec=GRAY, mew=1.0,
            zorder=4, label=r"$\epsilon$=16/255 + 28 dB hard scaling")
    ax.plot(sx, sy, linestyle="none", marker="*", markersize=8, color=ORANGE, zorder=5,
            label=r"$\epsilon$=16/255 + 28 dB soft penalty")
    ax.annotate(f"({hx:.2f} dB, {hy:.1f}%)", (hx, hy), textcoords="offset points",
                xytext=(6, -3), ha="left", va="top", fontsize=6, color=GRAY)
    ax.annotate(f"({sx:.2f} dB, {sy:.1f}%)", (sx, sy), textcoords="offset points",
                xytext=(-6, 3), ha="right", va="bottom", fontsize=6, color=ORANGE)
    ax.set_xlabel("Measured protected PSNR (dB)")
    ax.set_ylabel("ASR (%)")
    ax.set_xlim(24.5, 31.8)
    ax.set_ylim(45, 90)
    ax.xaxis.set_minor_locator(FixedLocator(np.arange(24.5, 32, 0.5)))
    ax.set_title("(b) Attack strength vs. image quality", pad=3)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in sorted(l, key=lambda t: not t.startswith("No penalty"))]
    leg = ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper right",
                    handlelength=1.4, borderpad=0.35)
    leg.get_frame().set_linewidth(0.5)
    fig.tight_layout(pad=0.3, h_pad=0.9)
    save(fig, "fig_iv_c4_budget")


def main() -> None:
    style()
    groups = runs_by_group()
    fig_pairing(groups)
    fig_anchor_count()
    fig_bars("iv_c2_proxy", "proxy", {"DINO": "DINO", "MAE": "MAE", "DINO+MAE": "DINO + MAE"},
             "DINO+MAE", r"Surrogate models ($\epsilon$=16/255)", "fig_iv_c2_proxy", groups)
    fig_bars("iv_c3_layers", "layers",
             {"6": "Layer 6", "8": "Layer 8", "10": "Layer 10", "6+8+10": "Layers 6+8+10"},
             "10", r"Feature-loss layer ($\epsilon$=16/255)", "fig_iv_c3_layers", groups)
    fig_budget()


if __name__ == "__main__":
    main()
