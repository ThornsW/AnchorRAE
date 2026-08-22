"""一次性批处理：训练 → 主线评估 → 附线评估。约 1 小时。

    python scripts/run_batch.py                 # 训练 + 评估 + 出表
    python scripts/run_batch.py --summary-only  # 只出表（在有结果的机器上跑）

## 本轮要跑什么

**ε=16 的天花板**（`--eps 16 --gen-input image`）。

现有的天花板 75.24% 是在 **ε=10** 下测的，而新跑出来的 ε=16 主线是 79.36%。
两个数不在同一个扰动预算下，**不能相除算达成度**，也不能说「超过了天花板」——
就像拿这次考试的分数去比上次考试的满分线。

跑完才知道加预算到底是「双方一起涨」还是「我们吃得更充分」，这决定主表用 ε=10
还是 ε=16。

> 想把 ε 曲线的达成度补全（8 / 10 / 16 三个点都有），在 `EXPERIMENTS` 里加一行
> `("ceiling-eps8", ["--eps", "8", "--gen-input", "image"])`，再多花 55 分钟。

## ⚠️ 天花板配置读数的两个注意事项

1. **可逆性数字没有意义。** `--gen-input image` 下生成器吃的是干净图，而恢复端
   只有受保护图，**推导不出 δ**。`eval.json` 里的 `recovery_psnr` 测的是「已知 δ
   时算术链走不走得通」，它假设你手上已经有 δ 了。`evaluate.py` 会打警告。
2. **锚点掩码依然生效**，那 6.25% 的像素照样不被扰动。这是刻意保留的 ——
   否则天花板会白得 6.25% 的可扰动面积，就分不清增益来自「看得多」还是「画得多」。

## 其他

**断点续跑**：进度写 `outputs/logs/batch_state.json`（沿用上一轮的文件，已完成的条目
会被跳过）。中途挂了直接重跑本脚本。想重做某组就把它从那个 json 里删掉。

**跑完自动出 ε 曲线表**，含达成度和保真度代价。
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "outputs" / "runs"
TRAIN, VAL = "data/imagenet100/train", "data/imagenet100/validation"
PATCH, STEPS, SEED = 4, 10000, 0
N_SSL, N_SUP = 10000, 2000               # 与所有历史 run 对齐，别改
MODELS = ["dino_vitb16", "mae_vitb16"]

LOGDIR = ROOT / "outputs" / "logs"
LOGDIR.mkdir(parents=True, exist_ok=True)
STATE = LOGDIR / "batch_state.json"
LOG = LOGDIR / f"batch_{datetime.now():%Y%m%d_%H%M%S}.log"

EXPERIMENTS = [
    ("ceiling-eps16", ["--eps", "16", "--gen-input", "image"]),
]

# ε 曲线用到的 run。前三个是本方案，ceiling-* 是对应预算下的天花板。
# eps10 用 8 月 6 日那次（论文主表用的就是它，56.80%）。
CURVE = [
    (8,  "eps8",           "ceiling-eps8"),
    (10, "__eps10__",      "__ceiling10__"),
    (16, "eps16",          "ceiling-eps16"),
]
FIXED = {                                  # 不在 state 里的历史 run
    "__eps10__":     "anchor_dino-mae_m3136_eps10_bs32_20260806_220400",
    "__ceiling10__": "anchor_dino-mae_m3136_eps10_imagein_bs32_20260807_033508",
}


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def run(cmd, title) -> bool:
    print(f"\n{'=' * 76}\n{title}\n{'=' * 76}", flush=True)
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 76}\n{title}\n{' '.join(map(str, cmd))}\n{'=' * 76}\n")
        # 两端都要显式 UTF-8，缺一边中文就是乱码：
        #   PYTHONIOENCODING 管子进程怎么**编码**（Windows 上输出到管道默认按 GBK）
        #   encoding="utf-8"  管我们这边怎么**解码**
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        code = p.wait()
        msg = f"\n[{title}] 退出码 {code}，{(time.time() - t0) / 60:.1f} 分钟\n"
        f.write(msg)
    print(msg, flush=True)
    return code == 0


def train(extra, title):
    """训练一组，返回新生成的 run 目录名。用前后目录求差定位 —— 比按时间挑最新的稳，
    也不依赖解析 stdout（Windows 上编码容易出岔子）。"""
    before = set(p.name for p in RUNS.glob("*")) if RUNS.exists() else set()
    ok = run([sys.executable, "scripts/train.py", "--data", TRAIN, "--patch", PATCH,
              "--max-steps", STEPS, "--model", *MODELS, *extra], title)
    new = sorted(set(p.name for p in RUNS.glob("*")) - before) if ok else []
    if len(new) != 1:
        print(f"⚠ 训练后新增了 {len(new)} 个目录（预期 1），无法定位", flush=True)
        return None
    return new[0]


def evaluate(run_name, tag) -> bool:
    ck = RUNS / run_name / "last.pth"
    if not ck.exists():
        print(f"⚠ 找不到 {ck}，跳过评估", flush=True)
        return False
    a = run([sys.executable, "scripts/evaluate_ssl.py", "--checkpoint", ck,
             "--data", VAL, "--num-images", N_SSL, "--seed", SEED],
            f"{tag} 主线评估（自监督，{N_SSL} 张）")
    b = run([sys.executable, "scripts/evaluate.py", "--checkpoint", ck,
             "--data", VAL, "--num-images", N_SUP, "--seed", SEED],
            f"{tag} 附线评估（有监督，{N_SUP} 张）")
    return a and b


def jload(p):
    for enc in ("utf-8", "gbk"):                 # 早期在 Windows 上写出过 GBK 的 json
        try:
            return json.loads(Path(p).read_text(encoding=enc))
        except Exception:
            continue
    return None


def metrics(run_name):
    """抽出汇总要用的数。返回 (数据, 缺失说明)，两者必有一个为 None。

    **不要静默返回 None** —— 训练机上删过 runs 目录，或者结果没传回来时，
    表里只显示「未跑」会让人以为实验没做，白白重跑一小时。
    """
    if not run_name:
        return None, "state 里没有这一项"
    d = RUNS / run_name
    if not d.exists():
        return None, f"目录不存在：{run_name}"
    ssl = jload(d / "eval_ssl.json")
    if not ssl:
        return None, f"缺 eval_ssl.json：{run_name}"
    m = ssl["metrics"]; ks = list(m)
    avg = lambda g, k: sum(m[e][g][k] for e in ks) / len(ks) * 100
    o = {"ssl": avg("A", "asr_cond"), "cos": avg("A", "cos") / 100,
         "B": avg("B", "asr_cond"),
         "AC": avg("A", "asr_cond") - avg("C", "asr_cond")}
    sup = jload(d / "eval.json")
    if sup:
        mm = sup["metrics"]; k2 = list(mm); rv = sup["reversibility"]
        o.update(sup=sum(mm[t]["A"]["asr_cond"] for t in k2) / len(k2) * 100,
                 rpsnr=rv["recovery_psnr"], ppsnr=rv["protected_psnr"],
                 of=rv["overflow_ratio"] * 100)
    return o, None


def summary(state):
    look = {**FIXED, **state}
    print(f"\n\n{'=' * 88}\nε 曲线：攻击强度 vs 保真度\n{'=' * 88}")
    print(f"{'ε':>4}{'本方案主线':>12}{'天花板':>10}{'达成度':>9}{'特征余弦':>10}"
          f"{'附线ASR':>10}{'恢复PSNR':>11}{'对抗PSNR':>11}{'溢出':>8}")
    print("-" * 88)
    missing = []
    for eps, own_k, ceil_k in CURVE:
        (a, ea), (c, ec) = metrics(look.get(own_k)), metrics(look.get(ceil_k))
        for k, e in ((own_k, ea), (ceil_k, ec)):
            if e:
                missing.append(f"  ε={eps:<3} {k:<16} {e}")
        if a is None:
            print(f"{eps:>4}{'缺数据':>12}")
            continue
        ceil = f"{c['ssl']:>9.2f}%" if c else f"{'未跑':>10}"
        rate = f"{a['ssl'] / c['ssl'] * 100:>8.1f}%" if c else f"{'—':>9}"
        print(f"{eps:>4}{a['ssl']:>11.2f}%{ceil}{rate}{a['cos']:>10.3f}"
              f"{a.get('sup', float('nan')):>9.2f}%{a.get('rpsnr', float('nan')):>11.2f}"
              f"{a.get('ppsnr', float('nan')):>11.2f}{a.get('of', float('nan')):>7.2f}%")
    print("-" * 88)
    if missing:
        print("\n⚠ 以下数据读不到（**不代表实验没跑**，多半是结果没传回本机）：")
        print("\n".join(missing))
        print("  只需把对应 run 目录下的 eval_ssl.json / eval.json 拷回来即可，"
              "不用拷 last.pth（94 MB）。")
    print("\n达成度 = 本方案 / 同预算的天花板。**必须同 ε 才能相除** —— 这正是本轮要补的。")
    print("恢复 / 对抗 PSNR 是本方案的；天花板那一列的可逆性数字无意义（它推导不出 δ）。")
    print("\n注：ε=10 一列用的是 8 月 6 日那次（56.80%，主表用它）。同配置跑过三次，")
    print("    均值 54.66、σ=2.28，所以达成度也有约 ±3 个点的不确定度。")
    print("\n判读：达成度明显高于 ε=10 → 多给的预算我们吃得比天花板充分，换主配置站得住；")
    print("      基本持平 → 只是双方一起涨，那主表留在 ε=10（与 dSVA / RAEncoder 同预算）。")


def main():
    state = load_state()
    # 工作流是「远端训练 → 结果拷回本机 → 本机分析」，所以要能只出表不训练
    if "--summary-only" in sys.argv:
        summary(state)
        return
    total = len(EXPERIMENTS)
    print(f"共 {total} 组，每组约 60 分钟。日志 {LOG}")
    print(f"进度文件 {STATE}（中途挂了直接重跑本脚本，已完成的会跳过）\n")

    for i, (name, extra) in enumerate(EXPERIMENTS, 1):
        tag = f"[{i}/{total}] {name}"
        rn = state.get(name)
        if rn and (RUNS / rn / "eval_ssl.json").exists() and (RUNS / rn / "eval.json").exists():
            print(f"{tag} 已完成（{rn}），跳过", flush=True)
            continue
        if not rn:
            rn = train(extra, f"{tag} 训练  {' '.join(extra)}")
            if not rn:
                print(f"{tag} ❌ 训练失败，跳到下一组", flush=True)
                continue
            state[name] = rn
            save_state(state)          # 训练比评估贵得多，先落盘
        evaluate(rn, tag)

    save_state(state)
    summary(state)
    print(f"\n完整日志 {LOG}")


if __name__ == "__main__":
    main()
