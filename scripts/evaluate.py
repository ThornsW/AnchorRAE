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
from evaluation import (attack_metrics, build_label_map, collect,  # noqa: E402
                        load_target, pairings, reversibility)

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
    imgs, deltas, labels = collect(generator, scheme, loader, device, args.num_images)
    del generator

    # ImageFolder 的类别索引 → ImageNet-1k 索引，用来算 ASR。映射不上的图不计入准确率
    label_map = build_label_map(loader.dataset.classes)
    labels_1k = label_map[labels]
    n_ok = int((labels_1k >= 0).sum())
    print(f"标签映射   : {n_ok}/{len(labels_1k)} 张图能对上 ImageNet-1k 类别")
    if n_ok == 0:
        labels_1k = None
        print("⚠ 全部映射失败，只报愚弄率")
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
    results = {}
    for name in args.targets:
        try:
            model, normalize = load_target(name, device)
        except Exception as e:
            print(f"  {name:<30} 加载失败: {str(e)[:40]}")
            continue
        results[name] = {k: attack_metrics(model, normalize, imgs, d, device,
                                           labels_1k, args.batch_size)
                         for k, d in variants.items()}
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    if not results:
        return

    keys = list(variants)

    def table(metric: str, title: str, note: str) -> list[float]:
        print("\n" + "=" * 74)
        print(f"{title}（{len(imgs)} 张图，越高越强）")
        print(f"  {note}")
        print("=" * 74)
        print(f"  {'目标模型':<30}{'干净acc':>9}" + "".join(f"{k.split()[0]:>9}" for k in keys)
              + f"{'A−C':>10}")
        print("-" * 74)
        for n, r in results.items():
            v = [r[k][metric] for k in keys]
            ca = r[keys[0]].get("clean_acc")
            print(f"  {n:<30}{f'{ca*100:.2f}%' if ca is not None else '—':>9}"
                  + "".join(f"{x * 100:8.2f}%" for x in v)
                  + f"{(v[0] - v[2]) * 100:+9.2f}%")
        mean = [sum(r[k][metric] for r in results.values()) / len(results) for k in keys]
        ca = [r[keys[0]].get("clean_acc") for r in results.values()]
        cam = sum(ca) / len(ca) if all(c is not None for c in ca) else None
        print("-" * 74)
        print(f"  {'平均':<30}{f'{cam*100:.2f}%' if cam is not None else '—':>9}"
              + "".join(f"{x * 100:8.2f}%" for x in mean)
              + f"{(mean[0] - mean[2]) * 100:+9.2f}%")
        return mean

    has_labels = "asr" in next(iter(results.values()))[keys[0]]
    if has_labels:
        table("asr", "ASR —— 对抗样本被分错的比例",
              "RAE 这条线（RAEncoder / SRAE）的口径。含模型自身的基础错误率")
        table("asr_cond", "条件 ASR —— 干净图本来分对、被攻击打错的比例",
              "最严格的口径，剔除了模型自身的错误")
    mean_fool = table("fooling", "愚弄率 —— top-1 预测改变的比例",
                      "dSVA 的口径，不需要标签。跟 dSVA 的数字对比要用这个")

    out = args.checkpoint.parent / "eval.json"
    # 必须显式 UTF-8：中文 Windows 的默认编码是 GBK，写出来的文件换台机器读不了
    out.write_text(json.dumps(
        {"checkpoint": str(args.checkpoint), "num_images": len(imgs),
         "metrics": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n结果已写入 {out}")

    gap = mean_fool[0] - mean_fool[2]
    print("\n" + "=" * 74)
    print(f"A − C = {gap * 100:+.2f} 个百分点（愚弄率口径）")
    if gap > 0.05:
        print("→ 逐图适配确实有效，锚点机制带来了真实的攻击增益。")
    elif gap > 0.01:
        print("→ 有增益但不大。需要更多图或更长训练才能确认。")
    else:
        print("→ 打乱配对几乎无影响，说明 δ 的逐图变化对攻击没有贡献。")
        print("  方案的价值只剩安全性，需要重新考虑定位。")
    print("=" * 74)


if __name__ == "__main__":
    main()
