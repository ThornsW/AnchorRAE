"""第四章批量运行：按 `jobs.py` 依次训练、评估，可随时中断后重跑续上。

    python scripts/ch4/run.py --list                  # 看任务、完成情况、剩余预计耗时
    python scripts/ch4/run.py                         # 全部跑完（建议在 tmux 里）
    python scripts/ch4/run.py --section IV-C-1        # 只跑某一节涉及的任务
    python scripts/ch4/run.py --only 'c256-.*'        # 按任务 id 正则筛选
    python scripts/ch4/run.py --eval-only             # 只评估已训练完的

## 怎么判断「已完成」

- 训练：运行目录里有 `train_done.json`（训练进程正常退出且 `last.pth` 步数达标后写入）。
  复用的已有运行首次检查时读一次 `last.pth` 的步数，达标就补写这个标记。
  中途断掉的训练会带 `--resume` 写回同一目录。
- 评估：有 `eval_ch4.json`，且其中的清单 sha256 与当前 `config/ch4/` 里的清单一致。

每个任务的输出写 `outputs/logs/ch4/<任务>.{train,eval}.log`，进度汇总写
`outputs/logs/ch4_state.json`。默认遇到失败就停；`--keep-going` 跳过失败的继续。
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jobs import DATA, JOBS, MANIFEST, SRAE_C256, STEPS, Job  # noqa: E402

RUNS = ROOT / "outputs" / "runs"
# SRAE (IV-B baseline) code is not distributed; its jobs are skipped when it is absent.
SRAE_AVAILABLE = (ROOT / "src" / "srae").is_dir() and (ROOT / "scripts" / "ch4" / "train_srae.py").exists()
LOGS = ROOT / "outputs" / "logs" / "ch4"
STATE = ROOT / "outputs" / "logs" / "ch4_state.json"
EVAL_HOURS = 0.15
PY = sys.executable
# 子进程一律 UTF-8：中文 Windows 默认按 GBK 写日志，碰到 ✓/❌ 这类字符会直接报错退出
ENV = os.environ | {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
if os.name == "nt":
    # 等同 `conda activate`：conda-forge 的 PyTorch 把 cuDNN 放在 Library\bin，cuDNN 再按 PATH
    # 加载自己的子库。不激活就直接调 python.exe 时会报 "Cannot load symbol cudnnGetVersion"
    _e = sys.prefix
    ENV["PATH"] = os.pathsep.join([_e, rf"{_e}\Library\mingw-w64\bin", rf"{_e}\Library\usr\bin",
                                   rf"{_e}\Library\bin", rf"{_e}\Scripts", rf"{_e}\bin", ENV.get("PATH", "")])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_path(job: Job) -> Path:
    return RUNS / job.run_dir


def train_done(job: Job, mark: bool = False) -> bool:
    """mark=True 时给达标的复用运行补写标记（只在真正执行时写，--list 不改任何文件）。"""
    d = run_path(job)
    if (d / "train_done.json").exists():
        return True
    if job.method == "srae":
        if job.reuse:
            return all((ROOT / p).exists() for p in SRAE_C256)
        return (d / "netG.pth").exists() and (d / "netR.pth").exists()
    if job.reuse and (d / "last.pth").exists():
        import torch

        step = int(torch.load(d / "last.pth", map_location="cpu").get("step", -1))
        if step >= STEPS:
            if mark:
                (d / "train_done.json").write_text(json.dumps({"step": step, "reused": True}))
            return True
        print(f"⚠ 复用目录 {job.run_dir} 的步数只有 {step}")
    return False


def eval_done(job: Job) -> bool:
    f = run_path(job) / "eval_ch4.json"
    if not f.exists():
        return False
    try:
        res = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    # 调试时用 --limit 跑出的部分结果不算数
    return res.get("manifest_sha256") == sha256(ROOT / MANIFEST[job.dataset]) and not res.get("limit")


def train_cmd(job: Job) -> list[str]:
    d = run_path(job)
    if job.method == "srae":
        return [PY, "scripts/ch4/train_srae.py", "--dataset", job.dataset, "--out-dir", str(d),
                "--seed", str(job.seed), *job.args]
    cmd = [PY, "scripts/train.py", "--data", DATA[job.dataset], *job.args,
           "--seed", str(job.seed), "--run-name", job.run_dir, "--save-dir", str(RUNS)]
    if (d / "last.pth").exists():
        cmd += ["--resume", str(d / "last.pth")]
    return cmd


def eval_cmd(job: Job) -> list[str]:
    d = run_path(job)
    cmd = [PY, "scripts/ch4/evaluate.py", "--manifest", MANIFEST[job.dataset]]
    if job.method == "srae":
        g, r = SRAE_C256 if job.reuse else (d / "netG.pth", d / "netR.pth")
        return cmd + ["--method", "srae", "--srae-g", str(g), "--srae-r", str(r), "--out-dir", str(d)]
    return cmd + ["--checkpoint", str(d / "last.pth")]


def finish_train(job: Job) -> None:
    d = run_path(job)
    rec = {"finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if job.method == "anchorrae":
        import torch

        rec["step"] = int(torch.load(d / "last.pth", map_location="cpu").get("step", -1))
        if rec["step"] < STEPS:
            raise RuntimeError(f"{job.id} 训练进程退出了，但 last.pth 只有 {rec['step']} 步")
    (d / "train_done.json").write_text(json.dumps(rec))


def execute(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} $ {' '.join(cmd)}\n")
        f.flush()
        return subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode


def load_state() -> dict:
    """进度记录只是留档，完成与否看结果文件。读坏了就改名留着，从空记录开始。"""
    if not STATE.exists():
        return {}
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        STATE.replace(STATE.with_suffix(f".bad_{time.strftime('%Y%m%d_%H%M%S')}.json"))
        return {}


def save_state(state: dict) -> None:
    """先写临时文件再替换：进程在写的途中被杀掉也不会留下半个文件。"""
    STATE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE)


def select(args) -> list[Job]:
    jobs = sorted(JOBS, key=lambda j: j.order)       # sorted 是稳定的，同 phase 保持声明顺序
    if args.section:
        jobs = [j for j in jobs if args.section in j.sections]
    if args.only:
        jobs = [j for j in jobs if re.fullmatch(args.only, j.id)]
    return jobs


def show(jobs: list[Job]) -> None:
    left_train = left_eval = 0.0
    print(f"{'#':>3} {'任务':<26}{'阶段':>4} {'种子':>4} {'训练':<6}{'评估':<6} 目录")
    for i, j in enumerate(jobs, 1):
        t, e = train_done(j), eval_done(j)
        left_train += 0 if t else j.hours
        left_eval += 0 if e else EVAL_HOURS
        tag = "复用" if j.reuse else ("✓" if t else "待训")
        print(f"{i:>3} {j.id:<26}{j.order:>4} {j.seed:>4} {tag:<6}{'✓' if e else '待评':<6} {j.run_dir}")
    n_new = sum(1 for j in jobs if not j.reuse)
    print(f"\n共 {len(jobs)} 个任务（新训练 {n_new}，复用 {len(jobs) - n_new}）。"
          f"剩余约 {left_train:.1f} GPU 小时训练 + {left_eval:.1f} 小时评估")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true")
    p.add_argument("--section", type=str, default=None)
    p.add_argument("--only", type=str, default=None, help="任务 id 的正则（全匹配）")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--log", type=Path, default=None,
                   help="本进程的输出追加写到这个文件（后台启动时用，见 windows/start.ps1）")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="模型权重缓存目录，TORCH_HOME / HF_HOME 指到它下面；不设则用系统默认 ~/.cache")
    args = p.parse_args()
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(args.log, "a", encoding="utf-8", buffering=1)
    if args.cache_dir:
        cache = args.cache_dir.resolve()
        ENV.update(TORCH_HOME=str(cache / "torch"), HF_HOME=str(cache / "huggingface"))

    jobs = select(args)
    if args.list:
        show(jobs)
        return
    for m in {MANIFEST[j.dataset] for j in jobs if not args.train_only}:
        if not (ROOT / m).exists():
            raise SystemExit(f"缺少样本清单 {m}，先跑 scripts/ch4/make_manifests.py")

    state, failed = load_state(), []
    for i, job in enumerate(jobs, 1):
        st = state.setdefault(job.id, {})
        print(f"[{i}/{len(jobs)}] {job.id}", flush=True)
        if job.method == "srae" and not SRAE_AVAILABLE:
            print("  skipped: SRAE code is not distributed (see THIRD_PARTY_NOTICES.md)", flush=True)
            continue
        if not train_done(job, mark=True):
            if args.eval_only:
                continue
            st["train_start"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save_state(state)
            code = execute(train_cmd(job), LOGS / f"{job.id}.train.log")
            st["train_code"] = code
            if code == 0:
                try:
                    finish_train(job)
                except RuntimeError as e:
                    code, st["train_error"] = 1, str(e)
            st["train_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save_state(state)
            if code != 0:
                print(f"  ❌ 训练失败，见 {LOGS / f'{job.id}.train.log'}", flush=True)
                failed.append(job.id)
                if not args.keep_going:
                    break
                continue
        if args.train_only or eval_done(job):
            continue
        st["eval_start"] = time.strftime("%Y-%m-%d %H:%M:%S")
        code = execute(eval_cmd(job), LOGS / f"{job.id}.eval.log")
        st |= {"eval_code": code, "eval_end": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_state(state)
        if code != 0:
            print(f"  ❌ 评估失败，见 {LOGS / f'{job.id}.eval.log'}", flush=True)
            failed.append(job.id)
            if not args.keep_going:
                break

    print("全部完成 ✅" if not failed else f"失败：{failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
