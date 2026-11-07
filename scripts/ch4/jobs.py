"""第四章全部任务的声明式清单。`run.py` 按它训练和评估，`summarize.py` 按它汇总。

每个配置（group）3 次重复。已有运行通过 `reuse` 指定目录名，只做新协议评估；
新训练的目录名固定为 `ch4_<任务 id>`，便于断点续跑。

种子：新训练用 42/43/44。已有运行保留原种子 —— 默认 ε=10 的三次是 42/43/42
（第三次与第一次同种子，但属两次独立训练；如实记录，不改名）。

执行顺序（phase）：0 = 复用运行的评估 → 1 IV-A-1 → 2 IV-C-1 → 3 IV-C-2 → 4 IV-C-4
→ 5 SRAE ImageNet-100 → 6 IV-C-3（层选择最后）。
"""

from dataclasses import dataclass

STEPS = 10000
# --ckpt-every 500：约 3 分钟存一次 last.pth，训练机中途停掉最多丢这么多
BASE = ("--patch", "4", "--model", "dino_vitb16", "mae_vitb16", "--max-steps", str(STEPS),
        "--ckpt-every", "500")
DATA = {"imagenet100": "data/imagenet100/train", "caltech256": "data/caltech256/train"}
MANIFEST = {"imagenet100": "config/ch4/imagenet100_eval.txt",
            "caltech256": "config/ch4/caltech256_eval.txt"}


@dataclass(frozen=True)
class Job:
    id: str                       # 唯一任务名，如 in100-anchor-e16-r2
    group: str                    # 同一配置的 3 次重复共用，如 in100-anchor-e16
    sections: tuple[str, ...]
    dataset: str                  # imagenet100 | caltech256
    args: tuple[str, ...] = ()    # 训练参数（不含 --data/--seed/--run-name）
    seed: int = 42
    reuse: str | None = None      # 已有运行目录名（outputs/runs 下）
    phase: int = 1
    hours: float = 1.0            # 新训练的预计 GPU 小时
    method: str = "anchorrae"     # anchorrae | srae

    @property
    def run_dir(self) -> str:
        return self.reuse or f"ch4_{self.id}"

    @property
    def order(self) -> int:
        return 0 if self.reuse else self.phase

    @property
    def reversible(self) -> bool:
        return self.method == "srae" or "--gen-input" not in self.args


def group(gid, sections, dataset, args, phase, hours=1.0, reuse=(), seeds=(42, 43, 44)):
    return [Job(id=f"{gid}-r{k}", group=gid, sections=tuple(sections), dataset=dataset,
                args=tuple(args), seed=s, reuse=reuse[k - 1] if k <= len(reuse) else None,
                phase=phase, hours=hours)
            for k, s in enumerate(seeds, 1)]


# 已有运行（docs/experiment-index.md「可优先复用的 10 个运行」）
OLD = "anchor_dino-mae_m3136_"
E10 = (OLD + "eps10_bs32_20260806_220400", OLD + "eps10_bs32_20260819_074922",
       OLD + "eps10_bs32_20260819_093554")
E16 = (OLD + "eps16_bs32_20260819_132113",)
IMG10 = (OLD + "eps10_imagein_bs32_20260807_033508",)
IMG16 = (OLD + "eps16_imagein_bs32_20260820_015723",)
E8 = (OLD + "eps8_bs32_20260819_142553",)
E12 = (OLD + "eps12_bs32_20260823_222612",)
H28 = (OLD + "eps16_psnr28h_bs32_20260823_232804",)
S28 = (OLD + "eps16_psnr28s_bs32_20260824_002952",)

MAIN = ("IV-A-1", "IV-A-2", "IV-B")
# 主实验（IV-A-1）每个配置 3 次；消融（IV-C-1～4）每个配置只跑 1 次（2026-11-02 决定），
# 种子 42，有已有运行的直接复用。消融里的默认配置用 IV-A-1 的 3 次。
ONCE = (42,)
IMG = ("--gen-input", "image")
PATCH = {196: "16", 784: "8", 3136: "4", 12544: "2"}

JOBS: list[Job] = []

# ---- IV-A-1（锚点输入兼作 IV-A-2 / IV-B，以及 IV-C 的默认配置）----
JOBS += group("in100-anchor-e10", MAIN + ("IV-C-1", "IV-C-4"), "imagenet100",
              BASE + ("--eps", "10"), 1, reuse=E10, seeds=(42, 43, 42))
JOBS += group("in100-anchor-e16", MAIN + ("IV-C-1", "IV-C-2", "IV-C-3", "IV-C-4"), "imagenet100",
              BASE + ("--eps", "16"), 1, reuse=E16)
JOBS += group("in100-image-e10", ("IV-A-1",), "imagenet100", BASE + ("--eps", "10") + IMG, 1, reuse=IMG10)
JOBS += group("in100-image-e16", ("IV-A-1",), "imagenet100", BASE + ("--eps", "16") + IMG, 1, reuse=IMG16)
for e in (10, 16):
    JOBS += group(f"c256-anchor-e{e}", MAIN, "caltech256", BASE + ("--eps", str(e)), 1)
    JOBS += group(f"c256-image-e{e}", ("IV-A-1",), "caltech256", BASE + ("--eps", str(e)) + IMG, 1)

# ---- IV-C-1 锚点数量（m=3136 即上面的默认配置）----
for e in (10, 16):
    for m in (196, 784, 12544):
        args = ("--patch", PATCH[m]) + BASE[2:] + ("--eps", str(e))
        JOBS += group(f"in100-m{m}-e{e}", ("IV-C-1",), "imagenet100", args, 2, seeds=ONCE)

# ---- IV-C-2 代理组合（双代理即 in100-anchor-e16）----
for proxy, hours in (("dino_vitb16", 0.6), ("mae_vitb16", 0.6)):
    args = ("--patch", "4", "--model", proxy, "--max-steps", str(STEPS), "--eps", "16")
    JOBS += group(f"in100-{proxy.split('_')[0]}-e16", ("IV-C-2",), "imagenet100", args, 3, hours,
                  seeds=ONCE)

# ---- IV-C-4 预算与感知惩罚（ε=10/16 无惩罚即默认配置）----
JOBS += group("in100-anchor-e8", ("IV-C-4",), "imagenet100", BASE + ("--eps", "8"), 4, reuse=E8,
              seeds=ONCE)
JOBS += group("in100-anchor-e12", ("IV-C-4",), "imagenet100", BASE + ("--eps", "12"), 4, reuse=E12,
              seeds=ONCE)
PSNR = ("--eps", "16", "--psnr-target", "28", "--psnr-lambda", "1.0")
JOBS += group("in100-psnr28h-e16", ("IV-C-4",), "imagenet100", BASE + PSNR + ("--psnr-mode", "hard"),
              4, reuse=H28, seeds=ONCE)
JOBS += group("in100-psnr28s-e16", ("IV-C-4",), "imagenet100", BASE + PSNR + ("--psnr-mode", "soft"),
              4, reuse=S28, seeds=ONCE)

# ---- SRAE（IV-B 基线）：Caltech 复用复现模型，ImageNet-100 训 1 次 ----
JOBS.append(Job(id="srae-c256", group="srae-c256", sections=("IV-B",), dataset="caltech256",
                reuse="srae_caltech256_repro_s42", method="srae", hours=0.0))
JOBS.append(Job(id="srae-in100", group="srae-in100", sections=("IV-B",), dataset="imagenet100",
                args=("--epochs", "36", "--lr-drops", "12", "24", "--batch-size", "64"),
                phase=5, method="srae", hours=6.0))

# ---- IV-C-3 特征层（最后执行；层 10 即 in100-anchor-e16）----
for layers in (("6",), ("8",), ("6", "8", "10")):
    JOBS += group(f"in100-L{'-'.join(layers)}-e16", ("IV-C-3",), "imagenet100",
                  BASE + ("--eps", "16", "--layer") + layers, 6, hours=1.1, seeds=ONCE)

# SRAE Caltech 复现模型的权重位置（见 checkpoints/srae/）
SRAE_C256 = ("checkpoints/srae/caltech256_repro_s42/netG_epoch_150_1.pth",
             "checkpoints/srae/caltech256_repro_s42/netR_epoch_150_1.pth")

assert len({j.id for j in JOBS}) == len(JOBS), "任务 id 重复"
