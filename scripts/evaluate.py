"""评估入口：A/B/C 置换检验 + 端到端可逆性。

    python scripts/evaluate.py --checkpoint outputs/runs/<run_dir>/last.pth \
        --data data/imagenet100/validation

锚点方案的参数（密钥、分块、尺寸、ε）默认从 checkpoint 同目录的 `env.json` 读取 ——
**这些必须与训练时完全一致，否则种子对不上，评估结果全是错的。** 命令行可以覆盖，
但除非你清楚在做什么，否则别动。

回答的三个问题：

1. **逐图扰动比通用扰动强吗？** → A vs B
2. **这种「强」是来自逐图适配，还是仅仅来自扰动的多样性？** → **A vs C（关键）**
3. **端到端能恢复到什么程度？** → 恢复 PSNR、溢出率
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme  # noqa: E402
from anchor_data import create_dataloader  # noqa: E402
from anchor_generator import AnchorGenerator  # noqa: E402
from evaluation import (collect, fooling_rate, load_target,  # noqa: E402
                        pairings, reversibility)

DEFAULT_TARGETS = [
    "resnet50",                      # CNN
    "vgg16",                         # CNN
    "densenet121",                   # CNN
    "vit_base_patch16_224",          # ViT（与代理同架构，属于最容易的情况）
    "swin_tiny_patch4_window7_224",  # ViT（异构）
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=str, required=True, help="评估集目录，建议用 validation")
    p.add_argument("--num-images", type=int, default=2000,
                   help="用多少张图。2000 张够稳，也够快")
    p.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0, help="C 组错配用的随机种子")
    p.add_argument("--device", type=str, default="cuda")
    # 以下默认从 env.json 读，一般不要手动指定
    p.add_argument("--key", type=str, default=None)
    p.add_argument("--patch", type=int, default=None)
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--eps", type=int, default=None)
    return p.parse_args()


def resolve_scheme_args(args):
    """优先用 env.json 里训练时的真实参数，避免手滑导致种子对不上。"""
    cfg = {}
    env = args.checkpoint.parent / "env.json"
    if env.exists():
        cfg = json.loads(env.read_text(encoding="utf-8"))
        print(f"从 {env} 读到训练参数")
    else:
        print(f"⚠ 没找到 {env}，改用命令行/默认值 —— 请自行确认与训练时一致")

    out = {}
    for k, default in (("key", "42" * 32), ("patch", 16), ("size", 224), ("eps", 10)):
        out[k] = getattr(args, k) if getattr(args, k) is not None else cfg.get(k, default)
    return out


def main():
    args = parse_args()
    cfg = resolve_scheme_args(args)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    scheme = AnchorScheme(key=bytes.fromhex(cfg["key"]), size=cfg["size"], patch=cfg["patch"])
    generator = AnchorGenerator(eps=cfg["eps"] / 255.0, patch=cfg["patch"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(ckpt["generator"])
    generator.eval()          # 必须 —— Dropout 和 BatchNorm 都要切走

    print(f"\ncheckpoint : {args.checkpoint}（step {ckpt.get('step', '?')}）")
    print(f"锚点       : m = {scheme.m}，种子 {scheme.grid}×{scheme.grid}，ε = {cfg['eps']}/255")

    loader = create_dataloader(root=args.data, size=cfg["size"], shuffle=True,
                               batch_size=args.batch_size, num_workers=args.num_workers,
                               drop_last=False)
    imgs, deltas = collect(generator, scheme, loader, device, args.num_images)
    del generator
    torch.cuda.empty_cache() if device.type == "cuda" else None

    # ---------- 端到端可逆性 ----------
    print("\n" + "=" * 66)
    print("端到端可逆性（uint8 整数通路，含量化与截断）")
    print("=" * 66)
    for k, v in reversibility(imgs, deltas, scheme).items():
        if isinstance(v, bool):
            print(f"  {'✅' if v else '❌'} {k}")
        elif "占比" in k:
            print(f"     {k:22s} {v * 100:.3f}%")
        else:
            print(f"     {k:22s} {v:.2f} dB" if v != float("inf") else f"     {k:22s} ∞")

    # ---------- A/B/C ----------
    variants = pairings(deltas, seed=args.seed)
    print("\n" + "=" * 66)
    print(f"A/B/C 置换检验 —— 愚弄率（{len(imgs)} 张图，越高越强）")
    print("=" * 66)
    header = f"{'目标模型':<32}" + "".join(f"{k.split()[0]:>10}" for k in variants)
    print(header + f"{'A−C':>10}")
    print("-" * len(header + " " * 10))

    results = {}
    for name in args.targets:
        try:
            model, normalize = load_target(name, device)
        except Exception as e:
            print(f"  {name:<30} 加载失败: {str(e)[:40]}")
            continue
        rates = {k: fooling_rate(model, normalize, imgs, d, device, args.batch_size)
                 for k, d in variants.items()}
        results[name] = rates
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

        vals = list(rates.values())
        print(f"  {name:<30}" + "".join(f"{v * 100:9.2f}%" for v in vals)
              + f"{(vals[0] - vals[2]) * 100:+9.2f}%")

    if results:
        mean = [sum(r[k] for r in results.values()) / len(results) for k in variants]
        print("-" * len(header + " " * 10))
        print(f"  {'平均':<30}" + "".join(f"{v * 100:9.2f}%" for v in mean)
              + f"{(mean[0] - mean[2]) * 100:+9.2f}%")

        out = args.checkpoint.parent / "eval.json"
        # 必须显式 UTF-8：中文 Windows 的默认编码是 GBK，写出来的文件换台机器读不了
        out.write_text(json.dumps(
            {"checkpoint": str(args.checkpoint), "num_images": len(imgs),
             "fooling_rate": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n结果已写入 {out}")

        gap = mean[0] - mean[2]
        print("\n" + "=" * 66)
        print(f"A − C = {gap * 100:+.2f} 个百分点")
        if gap > 0.05:
            print("→ 逐图适配确实有效，锚点机制带来了真实的攻击增益。")
        elif gap > 0.01:
            print("→ 有增益但不大。需要更多图或更长训练才能确认。")
        else:
            print("→ 打乱配对几乎无影响，说明 δ 的逐图变化对攻击没有贡献。")
            print("  方案的价值只剩安全性，需要重新考虑定位。")
        print("=" * 66)


if __name__ == "__main__":
    main()
