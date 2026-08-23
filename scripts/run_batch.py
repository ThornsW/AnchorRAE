"""一次性批处理：训练 → 主线评估 → 附线评估。约 1 小时。

    python scripts/run_batch.py                 # 训练 + 评估 + 出表
    python scripts/run_batch.py --summary-only  # 只出表（在有结果的机器上跑）

## 本轮要跑什么：PSNR 约束的两种实现，加一个等能量基线

ε=16 的软肋是对抗图 PSNR 只有 25.22 dB。原因不是 ε 大，是**几乎所有像素同时顶到
上界**（实测 `saturation_eps` = 0.58）。`ε·tanh` 只限制单个像素的最大值，限制不了
总能量。两种补法，各跑一组：

| 组 | 做法 | 改不改 δ |
|---|---|---|
| `--psnr-mode hard` | 生成 δ 之后，RMS 超标就整体缩回去 | **改**，评估从 env.json 读回 |
| `--psnr-mode soft` | 损失里加 `λ·[max(0, MSE/MSE_t − 1)]²` | 不改，只影响训练 |

## ⚠️ 第三组（ε=12）不能省 —— 没有它，前两组读不出任何结论

28 dB 对应的扰动能量，**恰好等于「ε≈11.6 全部用满」**（RMS 0.0398，而实测
`delta_rms/ε` 稳定在 0.885~0.908）。所以：

```
拿它跟 ε=16 比 PSNR   →  必赢，因为能量少了。这是废话
拿它跟 ε=12 比 ASR    →  才是真问题：同样的能量，非均匀分配能不能打赢均匀分配
```

**ε=12 那组的 PSNR 会落在 27.5 dB 附近，比新方案的 28 dB 略差**，也就是它用的能量
略多一点点。所以新方案要是赢了，结论偏保守，站得更稳。

判定门槛按项目实测的 run 间波动：主线 σ = 2.28，两个单次 run 相比 √2σ ≈ 3.2，
**差距要超过 6 个点才算读得出来**（见 AGENTS.md「训练的 run 间波动」）。

## 早停信号：盯 `saturation_eps`

训练日志里这个数如果**没怎么降**、只是 `delta_rms` 整体缩小了，说明生成器没在重新
分配，只是等比例缩水 —— 那就等价于直接降 ε，可以当场判负，不用等评估。
汇总表里会把它和 `adv_psnr` 一起列出来。

## 其他

**断点续跑**：进度写 `outputs/logs/batch_state.json`（沿用上一轮的文件，已完成的条目
会被跳过）。中途挂了直接重跑本脚本。想重做某组就把它从那个 json 里删掉。

**跑完自动出对照表并给判读**，包含饱和度这个早停信号。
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

TARGET_DB = "28"                           # 目标 PSNR，两组共用

EXPERIMENTS = [
    # ⚠️ 顺序有意义：基线先跑。前两组没有它就读不出结论
    ("eps12-baseline",    ["--eps", "12"]),
    ("eps16-psnr28-hard", ["--eps", "16", "--psnr-target", TARGET_DB,
                           "--psnr-mode", "hard"]),
    ("eps16-psnr28-soft", ["--eps", "16", "--psnr-target", TARGET_DB,
                           "--psnr-mode", "soft"]),
]

# 汇总表的行。键是 state 里的名字，`__xxx__` 是本地已有的历史 run。
ROWS = [
    ("ε=10（历史主表）",       "__eps10__"),
    ("ε=16（无约束）",         "__eps16__"),
    ("ε=12（等能量基线）★",    "eps12-baseline"),
    ("ε=16 + 28dB 硬缩放",     "eps16-psnr28-hard"),
    ("ε=16 + 28dB 软惩罚",     "eps16-psnr28-soft"),
]
FIXED = {                                  # 不在 state 里的历史 run
    "__eps10__": "anchor_dino-mae_m3136_eps10_bs32_20260806_220400",
    "__eps16__": "anchor_dino-mae_m3136_eps16_bs32_20260819_132113",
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
    ml = d / "metrics.jsonl"                 # 末步的训练侧诊断量
    if ml.exists():
        last = ml.read_text(encoding="utf-8").strip().splitlines()
        if last:
            t = json.loads(last[-1])
            o.update(sat=t.get("saturation_eps"), rms=t.get("delta_rms"))
    sup = jload(d / "eval.json")
    if sup:
        mm = sup["metrics"]; k2 = list(mm); rv = sup["reversibility"]
        o.update(sup=sum(mm[t]["A"]["asr_cond"] for t in k2) / len(k2) * 100,
                 rpsnr=rv["recovery_psnr"], ppsnr=rv["protected_psnr"],
                 of=rv["overflow_ratio"] * 100)
    return o, None


def summary(state):
    look = {**FIXED, **state}
    print(f"\n\n{'=' * 108}\nPSNR 约束：同样的能量，非均匀分配打不打得赢均匀分配\n{'=' * 108}")
    print(f"{'配置':<24}{'主线ASR':>10}{'附线ASR':>10}{'特征余弦':>10}{'对抗PSNR':>10}"
          f"{'恢复PSNR':>10}{'溢出':>8}{'B组':>7}{'A−C':>8}{'饱和度':>8}{'δRMS':>9}")
    print("-" * 108)
    missing, got = [], {}
    for label, key in ROWS:
        a, err = metrics(look.get(key))
        if err:
            missing.append(f"  {label:<24} {err}")
            print(f"{label:<24}{'缺数据':>10}")
            continue
        got[key] = a
        nan = float("nan")
        print(f"{label:<24}{a['ssl']:>9.2f}%{a.get('sup', nan):>9.2f}%{a['cos']:>10.3f}"
              f"{a.get('ppsnr', nan):>10.2f}{a.get('rpsnr', nan):>10.2f}"
              f"{a.get('of', nan):>7.2f}%{a['B']:>7.2f}{a['AC']:>8.2f}"
              f"{a.get('sat') or nan:>8.3f}{a.get('rms') or nan:>9.4f}")
    print("-" * 108)
    if missing:
        print("\n⚠ 以下读不到（**不代表实验没跑**，多半是结果没传回本机）：")
        print("\n".join(missing))
        print("  只需把对应 run 目录下的 eval_ssl.json / eval.json / metrics.jsonl 拷回来，"
              "不用拷 last.pth（94 MB）。")

    # ---- 判读 ----
    base = got.get("eps12-baseline")
    print("\n" + "=" * 108 + "\n判读\n" + "=" * 108)
    print("**只跟 ε=12 比，别跟 ε=16 比。** 28 dB 对应的能量 ≈「ε 11.6 全部用满」，")
    print("所以跟 ε=16 比 PSNR 必赢，那是废话；跟 ε=12 比 ASR 才是真问题。")
    print(f"门槛：主线 σ=2.28，两个单次 run 相比 √2σ≈3.2 → **差 6 个点以上才读得出**。\n")
    if not base:
        print("⚠ ε=12 基线还没有数，无法判读。先把它跑出来。")
    else:
        for label, key in ROWS[3:]:
            a = got.get(key)
            if not a:
                continue
            d = a["ssl"] - base["ssl"]
            verdict = ("✅ 赢，非均匀分配确实有价值" if d > 6 else
                       "❌ 输，等价于直接降 ε，砍掉" if d < -6 else
                       "⚠️ 读不出（差距在噪声内）—— 按『没有收益』处理")
            print(f"{label:<24} 主线 {a['ssl']:.2f}% vs 基线 {base['ssl']:.2f}%"
                  f"  →  {d:+.2f}  {verdict}")
        print("\n还要看两条：")
        print("  1. **饱和度**（saturation_eps）。如果它没怎么降、只有 δRMS 缩小了，")
        print("     说明生成器只是等比例缩水、没有重新分配 → 等价于降 ε，直接判负。")
        print("     参考：ε=16 无约束是 0.581，ε=10 是 0.669。")
        print("  2. **对抗 PSNR 有没有真达标**。硬缩放必须 ≥ 28.00（有数学保证）；")
        print("     软惩罚不保证，达不到就说明 λ 太小，但**别为此重调 λ 再跑**——")
        print("     『要调参才work』本身就是硬缩放胜出的理由。")
        print("\n选谁留谁：两组都赢就留硬缩放（零超参、有保证、训练/部署口径一致）；")
        print("只有一组赢就留那一组；都读不出就两个开关都保留为默认关闭的消融记录。")


def main():
    state = load_state()
    # 工作流是「远端训练 → 结果拷回本机 → 本机分析」，所以要能只出表不训练
    if "--summary-only" in sys.argv:
        summary(state)
        return
    total = len(EXPERIMENTS)
    print(f"共 {total} 组，每组约 60 分钟（训练 55 + 评估 5）。日志 {LOG}")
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
