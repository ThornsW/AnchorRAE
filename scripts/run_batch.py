"""一次性批处理：双路训练 → MAE 单路训练 → 三个 checkpoint 各评估一次。约 2 小时。

    python scripts/run_batch.py

要改就直接改下面的常量。终端输出同时写进 outputs/batch_<时间戳>.log。
"""

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "outputs" / "runs"
TRAIN = "data/imagenet100/train"
VAL = "data/imagenet100/validation"
PATCH, STEPS, SEED, N_IMG = 4, 10000, 0, 2000
# 已有的 DINO 单路 m=3136，重评一次好跟新的两组对齐抽图
BASELINE = RUNS / "anchor_dino_vitb16_m3136_eps10_bs32_20260805_230449" / "last.pth"

LOG = ROOT / "outputs" / f"batch_{datetime.now():%Y%m%d_%H%M%S}.log"


def run(cmd, title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"\n{'=' * 70}\n{title}\n{' '.join(map(str, cmd))}\n{'=' * 70}\n")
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
        f.write(f"\n[{title}] 退出码 {code}，{(time.time() - t0) / 60:.1f} 分钟\n")
    print(f"\n[{title}] 退出码 {code}，{(time.time() - t0) / 60:.1f} 分钟", flush=True)
    return code == 0


def train(models, title):
    """跑训练，返回新生成的 run 目录（失败返回 None）。用前后目录求差定位，
    比按时间挑最新的稳。"""
    before = set(RUNS.glob("*")) if RUNS.exists() else set()
    ok = run([sys.executable, "scripts/train.py", "--data", TRAIN, "--patch", PATCH,
              "--max-steps", STEPS, "--model", *models], title)
    new = sorted(set(RUNS.glob("*")) - before) if ok else []
    return new[0] if len(new) == 1 else None


def ev(ckpt, title):
    if not Path(ckpt).exists():
        print(f"⚠ 找不到 {ckpt}，跳过", flush=True)
        return False
    return run([sys.executable, "scripts/evaluate.py", "--checkpoint", ckpt,
                "--data", VAL, "--num-images", N_IMG, "--seed", SEED], title)


def main():
    done = []
    dual = train(["dino_vitb16", "mae_vitb16"], "[1/5] 训练 双路 DINO+MAE")
    done.append(("训练 双路", bool(dual)))
    mae = train(["mae_vitb16"], "[2/5] 训练 MAE 单路")
    done.append(("训练 MAE 单路", bool(mae)))

    for i, (d, name) in enumerate([(dual, "双路"), (mae, "MAE 单路")], start=3):
        done.append((f"评估 {name}",
                     ev(d / "last.pth", f"[{i}/5] 评估 {name}") if d else False))
    done.append(("评估 DINO 单路", ev(BASELINE, "[5/5] 评估 DINO 单路（基线重评）")))

    print(f"\n{'=' * 70}\n批处理结束\n{'=' * 70}")
    for name, ok in done:
        print(f"  {'✅' if ok else '❌'}  {name}")
    print(f"\n日志 {LOG}")
    print(f"双路 {dual}\nMAE  {mae}")
    print("\n结果看各 run 目录下的 eval.json。8 个目标模型按家族拆开看 ——"
          "主指标是 5 个 ViT 的平均，总平均会被 CNN 盖住。")


# 没有这行的话，import 这个模块就等于把整批训练跑起来
if __name__ == "__main__":
    main()
