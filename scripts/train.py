"""AnchorRAE 训练入口。

第 1 次实验（建立退化基线，不加 L_key）：

    python scripts/train.py --data data/imagenet100/train --max-steps 40000

冒烟测试（只验证跑不跑得起来）：

    python scripts/train.py --data data/imagenet100/train --max-steps 300 --log-every 20

续训：

    python scripts/train.py --data data/imagenet100/train --resume outputs/runs/<run_dir>/last.pth

上机第一件事先验证 5090 的核函数能跑（Blackwell 需要 CUDA 12.8+ 的构建）：

    python -c "import torch; print(torch.cuda.get_device_capability()); \
               x=torch.randn(4096,4096,device='cuda'); print((x@x).sum().item())"
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme  # noqa: E402
from anchor_data import NORMALIZE, create_dataloader  # noqa: E402
from anchor_generator import AnchorGenerator, rms_cap_from  # noqa: E402
from anchor_losses import build_criterion  # noqa: E402
from anchor_trainer import AnchorTrainer  # noqa: E402
from diverse_input import InputDiversity  # noqa: E402
from model import ViT  # noqa: E402
from dsva_utils import get_timestamp, setup_run  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # 数据
    p.add_argument("--data", type=str, required=True, help="训练集目录（ImageFolder 结构）")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--augment", action="store_true",
                   help="随机裁剪+翻转。只有小数据集才需要，ImageNet-100 规模下不用")
    p.add_argument("--batch-size", type=int, default=32, help="与 dSVA 对齐，改了要跟着调 lr")
    p.add_argument("--num-workers", type=int, default=8)

    # 锚点
    p.add_argument("--key", type=str, default="42" * 32, help="密钥（十六进制）")
    p.add_argument("--patch", type=int, default=16, help="分块边长，16 → m=196")
    p.add_argument("--gen-input", choices=["seed", "image"], default="seed",
                   help="生成器吃什么。seed = 本方案（可逆）；"
                        "image = 吃干净图，等价 dSVA。"
                        "⚠️ image 不可逆，只用来量『为可逆付出的代价』，不能拿去保护数据")
    p.add_argument("--upsample", choices=["nearest", "bilinear", "bicubic"],
                   default="nearest",
                   help="种子放大到全分辨率的方式，默认 nearest 与既有实验一致。"
                        "nearest 的硬块边界会在 δ 里留下周期 = patch 的网格伪影"
                        # argparse 会对 help 串做 % 展开，字面百分号必须写成 %%
                        "（实测占总能量约 10%%，且其中大部分是攻击力≈0 的通用成分）；"
                        "bilinear 抹平边界。孰优只能看 evaluate.py，别看训练损失")

    # 代理模型（dSVA 的默认配置）
    p.add_argument("--model", nargs="+", default=["dino_vitb16"],
                   help="一个 = 单路；两个 = 双路。dSVA 的联合配置是 "
                        "`--model dino_vitb16 mae_vitb16`")
    p.add_argument("--vit-stride", type=int, default=16,
                   help="ViT 的 patch stride，跟锚点分块无关，别混")
    p.add_argument("--layer", type=int, nargs="+", default=[10],
                   help="特征层，默认 10（倒数第二层）。给多个值（如 6 8 10）时各层余弦取平均，"
                        "注意力层仍由 --attn-layer 决定")
    p.add_argument("--facet", nargs="+", default=None,
                   help="每个模型的 facet。默认按 dSVA：MAE 用 query，其余用 key")
    p.add_argument("--weights", nargs="+", type=float, default=None,
                   help="每路的权重。默认均分（双路即 λ=0.5，与 dSVA 一致）")
    p.add_argument("--attn-layer", type=int, default=10, help="设为 -1 关掉注意力加权")
    p.add_argument("--coord", choices=["none", "offset", "full"], default="none",
                   help="给生成器补坐标通道（CoordConv）。offset = 加块内偏移 dx,dy；"
                        "full = 再加绝对位置 grid_x,grid_y。"
                        "动机：卷积平移等变，结构上表达不了密钥决定的固定偏移图。"
                        "⚠️ full 有反向风险（绝对位置更易产出通用扰动，实测攻击力≈0），先用 offset。"
                        "由密钥派生，恢复端能重算，不增加边信道")
    p.add_argument("--global-branch", action="store_true",
                   help="瓶颈处加轻量全局分支（池化到 14×14 → 2 层注意力 → 放回）。"
                        "14×14 正好是 ViT-B/16 的 token 数。输出 1x1 卷积零初始化，"
                        "训练起点与不加时逐位相同。约 +1.7M 参数（+22%%）")
    p.add_argument("--input-diversity", choices=["none", "resize", "shift"],
                   default="none",
                   help="训练时给损失路径加随机变换（DI-FGSM 那一路），治过拟合代理模型。"
                        "resize = 随机缩放+padding（标准做法，但会削 δ 的高频）；"
                        "shift = 只随机平移（保住频谱，多样性弱些）。"
                        "**只影响训练，不进部署** —— 可逆性和老 checkpoint 都不受影响")
    p.add_argument("--di-prob", type=float, default=0.7,
                   help="DI 每步施加的概率，文献常用 0.7")
    p.add_argument("--di-low", type=float, default=0.85,
                   help="--input-diversity resize 专用，最小缩放比例（0.85 → 224 缩到 190）")
    p.add_argument("--di-shift", type=int, default=16,
                   help="--input-diversity shift 专用，最大平移像素数")
    p.add_argument("--loss", choices=["cosine", "infonce"], default="cosine",
                   help="cosine = dSVA 原版（默认）；infonce = RAEncoder 那种对比损失，"
                        "多用同批其他图当负样本。**两者的损失值不可比**")
    p.add_argument("--infonce-temp", type=float, default=0.1,
                   help="InfoNCE 的温度 τ，只在 --loss infonce 时生效")

    # 训练
    p.add_argument("--eps", type=int, default=10, help="8 位尺度上的扰动上界")
    p.add_argument("--tanh-temp", type=float, default=1.0,
                   help="tanh 温度 τ：δ = ε·tanh(x/τ)。1.0 = 原行为。"
                        "τ > 1 拉平曲线、缓解饱和，代价是网络可能放大 x 抵消掉，"
                        "效果看 metrics.jsonl 里的 saturation_eps")
    p.add_argument("--psnr-target", type=float, default=0.0,
                   help="受保护图的目标 PSNR（dB），0 = 关闭（默认，与既有实验逐位等价）。"
                        "L∞ 只管单个像素的最大值，管不了『多少像素同时顶到上界』——"
                        "实测 ε=16 时 58%% 的像素贴着 ±ε，所以图糊。这个开关卡住总能量，"
                        "逼生成器把预算花在更有效的位置。建议先试 28。"
                        "⚠️ 判据是跟**等能量的 ε** 比 ASR（28 dB ≈ ε 11.6/255），"
                        "跟原来的 ε 比 PSNR 是废话")
    p.add_argument("--psnr-mode", choices=["hard", "soft"], default="hard",
                   help="hard = 生成 δ 之后直接把超标的整体缩回去。硬保证达标、零超参，"
                        "**会改变 δ**，评估时从 env.json 自动读回；"
                        "soft = 往损失里加惩罚项（λ 见 --psnr-lambda）。不保证达标，"
                        "但 δ 的生成方式不变，评估不需要读回")
    p.add_argument("--psnr-lambda", type=float, default=1.0,
                   help="--psnr-mode soft 专用。惩罚项是 (MSE/MSE_target − 1)² 的批均值，"
                        "起步约 0.5，与 L_adv（0.5~0.8）同量级，所以 1.0 是合理起点")
    p.add_argument("--lr", type=float, default=2e-4, help="dSVA 和 RAEncoder 都用这个值")
    p.add_argument("--max-steps", type=int, default=40000,
                   help="按步数不按 epoch。dSVA 的 1 epoch ≈ 40000 步")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=2000, help="覆盖式保存 last.pth 的间隔")
    p.add_argument("--keep-every", type=int, default=0,
                   help="额外保留不被覆盖的 step_XXXXXX.pth，0 = 关闭。想事后评估中间步数才需要")
    p.add_argument("--resume", type=str, default=None)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--save-dir", type=str, default="outputs/runs")
    p.add_argument("--run-name", type=str, default=None,
                   help="固定运行目录名（批量脚本用），续训时写回同一目录；默认按配置 + 时间戳命名")
    args = p.parse_args()
    # 单层时存成整数，env.json 与既有运行完全一致
    if len(args.layer) == 1:
        args.layer = args.layer[0]
    return args


def main():
    args = parse_args()

    # dSVA 的约定：MAE 取 query facet，DINO 取 key
    facets = args.facet or ["query" if "mae" in m else "key" for m in args.model]
    weights = args.weights or [1.0 / len(args.model)] * len(args.model)
    if not len(args.model) == len(facets) == len(weights):
        raise SystemExit(f"--model/--facet/--weights 数量不一致："
                         f"{len(args.model)}/{len(facets)}/{len(weights)}")

    tag = "-".join(m.replace("_vitb16", "") for m in args.model)
    # τ=1 和 seed 输入是默认值，不进目录名，保持与已有 run 的命名一致
    temp_tag = "" if args.tanh_temp == 1.0 else f"_t{args.tanh_temp:g}"
    in_tag = "" if args.gen_input == "seed" else f"_{args.gen_input}in"
    loss_tag = "" if args.loss == "cosine" else f"_{args.loss}"
    up_tag = "" if args.upsample == "nearest" else f"_{args.upsample}"
    di_tag = "" if args.input_diversity == "none" else f"_di{args.input_diversity}"
    co_tag = "" if args.coord == "none" else f"_coord{args.coord}"
    gb_tag = "_gb" if args.global_branch else ""
    ps_tag = ("" if args.psnr_target <= 0
              else f"_psnr{args.psnr_target:g}{args.psnr_mode[0]}")   # 28h / 28s
    layers = args.layer if isinstance(args.layer, list) else [args.layer]
    ly_tag = "" if layers == [10] else "_L" + "-".join(map(str, layers))
    run_id = args.run_name or (
        f"anchor_{tag}_m{(args.size // args.patch) ** 2}"
        f"_eps{args.eps}{temp_tag}{in_tag}{loss_tag}{up_tag}{co_tag}{gb_tag}{di_tag}"
        f"{ps_tag}{ly_tag}"
        f"_bs{args.batch_size}_{get_timestamp()}")
    run_dir = setup_run(args.seed, args.save_dir, run_id, args=vars(args))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # 训练不需要可重现，TF32 是几乎白送的加速。
        # 注意：保护和恢复必须锁 fp32，否则 δ 会在量化边界翻。
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    scheme = AnchorScheme(key=bytes.fromhex(args.key), size=args.size, patch=args.patch)
    generator = AnchorGenerator(eps=args.eps / 255.0, patch=args.patch,
                                tanh_temp=args.tanh_temp,
                                input_mode=args.gen_input,
                                upsample=args.upsample,
                                coord=args.coord, coord_source=scheme,
                                global_branch=args.global_branch,
                                rms_cap=rms_cap_from(vars(args)),
                                mask_source=scheme).to(device)

    # 每个代理模型一条损失。双路时 AnchorTrainer 会分别反向，显存只占一份 ViT
    criteria = []
    for name, facet, w in zip(args.model, facets, weights):
        vit = ViT.from_pretrained(name, stride=args.vit_stride).to(device)
        criteria.append((w, build_criterion(args.loss, model=vit, layer=args.layer,
                                            facet=facet, attn_layer=args.attn_layer,
                                            temperature=args.infonce_temp)))
    optimizer = torch.optim.Adam(generator.parameters(), lr=args.lr)
    loader = create_dataloader(
        root=args.data, size=args.size, augment=args.augment,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    diversity = InputDiversity(mode=args.input_diversity, prob=args.di_prob,
                               low=args.di_low, max_shift=args.di_shift)
    trainer = AnchorTrainer(generator, scheme, criteria, NORMALIZE, optimizer, device,
                            diversity=diversity,
                            # 软约束走损失，硬约束走生成器 —— 只会有一条生效
                            psnr_target=(args.psnr_target
                                         if args.psnr_mode == "soft" else 0.0),
                            psnr_lambda=args.psnr_lambda)
    start_step = trainer.load(args.resume) if args.resume else 0

    print(f"\n运行目录 : {run_dir}")
    print(f"锚点     : m = {scheme.m}（占全图 {scheme.m / args.size**2 * 100:.2f}%），"
          f"种子 {scheme.grid}×{scheme.grid}")
    if args.tanh_temp != 1.0:
        print(f"tanh 温度: τ = {args.tanh_temp}（评估时会从 env.json 自动读回，别手动传）")
    if diversity.enabled:
        extra = (f"缩放下限 {args.di_low}" if args.input_diversity == "resize"
                 else f"最大平移 {args.di_shift}px")
        print(f"输入多样性: {args.input_diversity}（概率 {args.di_prob}，{extra}）"
              f"\n           只作用于损失，不进部署 —— 可逆性不受影响，评估无需传参"
              f"\n           训练损失会系统性高于 eval 损失，那是变换造成的，不是异常")
    if args.psnr_target > 0:
        r = 10.0 ** (-args.psnr_target / 20.0)
        # 实测 delta_rms/ε 在 0.885~0.908，取 0.9 反推等能量的 ε
        print(f"PSNR 约束: 目标 {args.psnr_target:g} dB（{args.psnr_mode}），"
              f"δ 的 RMS 上限 {r:.4f}，等能量的 ε ≈ {r / 0.9 * 255:.1f}/255")
        print("           判据：跟等能量的 ε 比 ASR。跟原来的 ε 比 PSNR 是废话")
        if args.psnr_mode == "hard":
            print("           硬缩放会改变 δ，评估时从 env.json 自动读回，别手动传")
        else:
            print(f"           软惩罚 λ = {args.psnr_lambda:g}，只影响训练，评估无需传参"
                  f"\n           不保证达标 —— 看日志里的 adv_psnr 和 psnr_penalty")
    if args.coord != "none":
        print(f"坐标通道 : {args.coord}（评估时会从 env.json 自动读回，别手动传）")
    if args.global_branch:
        n = sum(q.numel() for q in generator.global_branch.parameters())
        print(f"全局分支 : 14×14 / 2 层 / 8 头，+{n:,} 参数（零初始化，起点等价于不加）")
    if args.upsample != "nearest":
        print(f"种子放大 : {args.upsample}（评估时会从 env.json 自动读回，别手动传）"
              f"\n           判据只能是 evaluate.py 的 ASR —— 训练损失与迁移能力负相关")
    if args.gen_input == "image":
        print("⚠️ 诊断模式 : 生成器吃干净图（等价 dSVA）。**这个配置不可逆** —— "
              "恢复端拿不到干净图，产出的扰动减不回去。只用来当参照系。")
    if args.loss != "cosine":
        print(f"损失     : {args.loss}（τ = {args.infonce_temp}）"
              f"　⚠️ 损失值与 cosine 不可比，好坏只能跑评估判断")
    for name, facet, w in zip(args.model, facets, weights):
        print(f"代理模型 : {name:<14} layer {layers}  facet {facet:<6} 权重 {w}")
    print(f"步数     : {start_step} → {args.max_steps}\n")

    trainer.train(loader, run_dir, max_steps=args.max_steps,
                  log_every=args.log_every, ckpt_every=args.ckpt_every,
                  keep_every=args.keep_every, start_step=start_step)


if __name__ == "__main__":
    main()
