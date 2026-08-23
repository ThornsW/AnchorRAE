"""自监督编码器评估线 —— 打表征，不打分类器。

    python scripts/evaluate_ssl.py --checkpoint outputs/runs/<run_dir>/last.pth \
        --data data/imagenet100/validation

和 `evaluate.py` 是**互补**的两条线，不是替代关系：

| | evaluate.py | 本脚本 |
|---|---|---|
| 目标 | 8 个 ImageNet-1k **有监督分类器** | 4 个**自监督编码器**（ResNet50） |
| 指标 | 愚弄率 / ASR | kNN 准确率跌幅 + 特征余弦相似度 |
| 对应的威胁模型 | 攻击者拿去做推理 | 攻击者拿去**学表征**（我们真正声称的那个） |

两边都是黑盒：代理是 DINO / MAE 的 ViT-B/16，这里的目标是四种不同方法训出来的
ResNet50。**不要把代理本身加进目标列表** —— 那是白盒，正是我们批评 RAEncoder 的地方。

结果写进 checkpoint 同目录的 `eval_ssl.json`（不覆盖 `eval.json`）。
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme  # noqa: E402
from anchor_data import create_dataloader  # noqa: E402
from anchor_generator import AnchorGenerator, rms_cap_from  # noqa: E402
from dsva_utils import set_seed  # noqa: E402
from evaluation import PAIRING_LABELS, collect, pairings  # noqa: E402
from ssl_eval import SSL_ENCODERS, encode_all  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=str, required=True, help="评估集目录，建议用 validation")
    p.add_argument("--num-images", type=int, default=2000,
                   help="kNN 底库和查询用的是同一批图，太少的话每类样本不够")
    p.add_argument("--targets", nargs="+", default=list(SSL_ENCODERS))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0,
                   help="与 evaluate.py 用同一个值，两条线才是同一批图")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def resolve(args):
    """锚点参数一律从训练时的 env.json 读，手动指定容易把种子搞错。"""
    env = args.checkpoint.parent / "env.json"
    cfg = json.loads(env.read_text(encoding="utf-8")) if env.exists() else {}
    if not cfg:
        print(f"⚠ 没找到 {env}，用默认值 —— 请自行确认与训练时一致")
    return {
        "key": cfg.get("key", "42" * 32),
        "patch": cfg.get("patch", 16),
        "size": cfg.get("size", 224),
        "eps": cfg.get("eps", 10),
        "tanh_temp": cfg.get("tanh_temp", 1.0),
        "gen_input": cfg.get("gen_input", "seed"),
        "upsample": cfg.get("upsample", "nearest"),
        "coord": cfg.get("coord", "none"),
        "global_branch": cfg.get("global_branch", False),
        # 只有 hard 模式会改变 δ，soft 模式不用读回
        "rms_cap": rms_cap_from(cfg),
    }


def main():
    args = parse_args()
    cfg = resolve(args)
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    scheme = AnchorScheme(key=bytes.fromhex(cfg["key"]), size=cfg["size"], patch=cfg["patch"])
    generator = AnchorGenerator(eps=cfg["eps"] / 255.0, patch=cfg["patch"],
                                tanh_temp=cfg["tanh_temp"],
                                input_mode=cfg["gen_input"],
                                upsample=cfg["upsample"],
                                coord=cfg["coord"], coord_source=scheme,
                                global_branch=cfg["global_branch"],
                                rms_cap=cfg["rms_cap"], mask_source=scheme).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(ckpt["generator"])
    generator.eval()

    print(f"\ncheckpoint : {args.checkpoint}（step {ckpt.get('step', '?')}）")
    print(f"锚点       : m = {scheme.m}，ε = {cfg['eps']}/255"
          + (f"，放大 {cfg['upsample']}" if cfg["upsample"] != "nearest" else "")
          + (f"，RMS≤{cfg['rms_cap']:.4f}" if cfg["rms_cap"] else "")
          + ("　⚠️ 诊断模式（生成器吃干净图）" if cfg["gen_input"] == "image" else ""))
    print(f"随机种子   : {args.seed}")

    loader = create_dataloader(root=args.data, size=cfg["size"], shuffle=True,
                               batch_size=args.batch_size, num_workers=args.num_workers,
                               drop_last=False, seed=args.seed)
    imgs, deltas, labels = collect(generator, scheme, loader, device, args.num_images)
    del generator
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_cls = int(labels.max()) + 1
    print(f"标签       : 直接用 ImageFolder 的 {n_cls} 类，不需要映射到 ImageNet-1k")

    variants = pairings(deltas, seed=args.seed)
    results = encode_all(imgs, variants, labels, device, args.targets, args.batch_size)
    if not results:
        print("❌ 一个编码器都没加载成功")
        return

    keys = list(variants)
    legend = "　".join(f"{k} = {PAIRING_LABELS[k]}" for k in keys)
    name_w = max(len(n) for n in results) + 2
    rule = name_w + 9 * (len(keys) + 1) + 12

    def table(metric: str, title: str, note: str):
        print("\n" + "=" * rule)
        print(f"{title}（{len(imgs)} 张图）")
        print(f"  {note}")
        print(f"  {legend}")
        print("=" * rule)
        # 「无扰动」列必须和 A/B/C 同量纲，否则会被读成「攻击只提升了几个点」：
        # ASR 表里放干净图的**错误率**（1 − kNN 准确率），不是准确率
        def base_of(r):
            return 1.0 - r["clean_acc"] if metric == "asr" else 1.0

        print(f"  {'自监督编码器':<{name_w}}{'无扰动':>9}" + "".join(f"{k:>9}" for k in keys)
              + f"{'A−C':>10}")
        print("-" * rule)
        for n, r in results.items():
            v = [r[k][metric] for k in keys]
            print(f"  {n:<{name_w}}{base_of(r) * 100:8.2f}%"
                  + "".join(f"{x * 100:8.2f}%" for x in v)
                  + f"{(v[0] - v[2]) * 100:+9.2f}%")
        mean = [sum(r[k][metric] for r in results.values()) / len(results) for k in keys]
        bm = sum(base_of(r) for r in results.values()) / len(results)
        print("-" * rule)
        print(f"  {'平均':<{name_w}}{bm * 100:8.2f}%"
              + "".join(f"{x * 100:8.2f}%" for x in mean)
              + f"{(mean[0] - mean[2]) * 100:+9.2f}%")
        return mean

    table("asr", "kNN ASR —— 表征被打到认不出来的比例",
          "1 − kNN 准确率。「无扰动」列是编码器自己的基础错误率，这部分不是我们打出来的")
    table("asr_cond", "条件 kNN ASR —— 干净图本来判对、被打错的比例",
          "剔除了编码器自身的错误，最严格的口径")
    mean_cos = table("cos", "特征余弦相似度 —— 表征被推开了多少",
                     "**越低越好**，与 kNN 无关，不受投票超参影响")

    out = args.checkpoint.parent / "eval_ssl.json"
    out.write_text(json.dumps(
        {"checkpoint": str(args.checkpoint), "step": ckpt.get("step"),
         "num_images": len(imgs), "seed": args.seed, "num_classes": n_cls,
         "targets": list(results), "anchor": cfg, "metrics": results},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果已写入 {out}")

    print("\n" + "=" * rule)
    print(f"A 组把特征相似度从 1.00 推到了 {mean_cos[0]:.3f}"
          f"（错配组 C 只推到 {mean_cos[2]:.3f}）")
    print("这条线和 evaluate.py 是互补的：那边看有监督分类器，这边看自监督表征。")
    print("=" * rule)


if __name__ == "__main__":
    main()
