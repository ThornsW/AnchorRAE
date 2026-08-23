"""把整条流水线画成一张图，用来直观检查和放进论文。

    python scripts/visualize.py --checkpoint outputs/runs/<run_dir>/last.pth \
        --data data/imagenet100/validation --num 3

每行一张图，六列依次是：

| 列 | 内容 | 说明 |
|---|---|---|
| Original | 原图 x | 224×224 uint8 |
| Anchors | **提取出来的**锚点 | 密钥选中的那些像素，其余填黑。占全图 6.25% |
| Generator input | **喂进生成器的**锚点 | 上一列压成 56×56 再最近邻铺回 224×224 的稠密马赛克 |
| Perturbation | 生成的扰动 δ | 中灰 = 0，越白越正、越黑越负。已按 ±ε 拉满对比度 |
| Protected | 受保护图 x_p | δ 贴到 x 上，锚点处不动 |
| Recovered | 恢复图 x_r | 从 x_p 读回种子 → 重建 δ → 相减 |

**全程走真实的 uint8 整数通路**（`anchor.protect` / `anchor.recover`），
所以最后一列就是实际能恢复出来的东西，不是理论值。

只依赖 PIL，不需要 matplotlib。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme, protect, quantize, recover  # noqa: E402
from anchor_data import create_dataloader  # noqa: E402
from anchor_generator import AnchorGenerator, rms_cap_from  # noqa: E402
from dsva_utils import set_seed  # noqa: E402

COLUMNS = ["Original", "Anchors (extracted)", "Generator input",
           "Perturbation (mid=0)", "Protected", "Recovered"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--num", type=int, default=3, help="画几行（几张图）")
    p.add_argument("--out", type=Path, default=None,
                   help="输出 PNG。默认写到 checkpoint 同目录的 pipeline.png")
    p.add_argument("--scale", type=int, default=1,
                   help="放大倍数，最近邻。锚点是单像素，看不清就开 2")
    p.add_argument("--zoom", type=int, default=48,
                   help="另存一张局部放大图，取中心 N×N 像素。"
                        "锚点占比只有 6.25%%，不放大根本看不见。设 0 关闭")
    p.add_argument("--seed", type=int, default=0, help="与评估脚本一致，抽到同一批图")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def load_font(size: int):
    """找个能用的字体。全部找不到就退回 PIL 自带的位图字体。"""
    for path in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # 老版本 Pillow 的 load_default 不吃 size
        return ImageFont.load_default()


def to_img(arr: np.ndarray) -> Image.Image:
    """(3, H, W) uint8 → PIL 图。"""
    return Image.fromarray(arr.transpose(1, 2, 0))


def main():
    args = parse_args()
    env = args.checkpoint.parent / "env.json"
    cfg = json.loads(env.read_text(encoding="utf-8")) if env.exists() else {}
    key = cfg.get("key", "42" * 32)
    patch, size, eps = cfg.get("patch", 16), cfg.get("size", 224), cfg.get("eps", 10)
    gen_input = cfg.get("gen_input", "seed")

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    scheme = AnchorScheme(key=bytes.fromhex(key), size=size, patch=patch)

    generator = AnchorGenerator(eps=eps / 255.0, patch=patch,
                                tanh_temp=cfg.get("tanh_temp", 1.0),
                                input_mode=gen_input,
                                upsample=cfg.get("upsample", "nearest"),
                                coord=cfg.get("coord", "none"), coord_source=scheme,
                                global_branch=cfg.get("global_branch", False),
                                rms_cap=rms_cap_from(cfg),
                                mask_source=scheme).to(device)
    generator.load_state_dict(torch.load(args.checkpoint, map_location=device)["generator"])
    generator.eval()          # 必须 —— Dropout 会让同一个种子吐出不同的 δ

    print(f"checkpoint : {args.checkpoint}")
    print(f"锚点       : m = {scheme.m}（占全图 {scheme.m / size**2 * 100:.2f}%），"
          f"种子 {scheme.grid}×{scheme.grid}，ε = {eps}/255")
    if gen_input == "image":
        print("⚠️ 这个 checkpoint 是干净图输入的诊断模式 —— 不可逆，最后一列没有意义")

    loader = create_dataloader(root=args.data, size=size, shuffle=True, batch_size=args.num,
                               num_workers=0, drop_last=False, seed=args.seed)
    imgs = next(iter(loader))[0][:args.num].to(device).float()

    with torch.no_grad():
        z = imgs if gen_input == "image" else scheme.seed(imgs, index=scheme.torch_indices(device))
        delta = generator(z) * scheme.torch_mask(device)

    # 转成部署时的真实形态：uint8 原图 + 整数扰动
    x_u8 = (imgs * 255.0).round().to(torch.uint8).cpu().numpy()
    d_int = quantize(delta.cpu().numpy(), eps)
    xp_u8, overflow = protect(x_u8, d_int, scheme.mask)
    xr_u8 = recover(xp_u8, d_int, scheme.mask)

    ys, xs = scheme.coords[:, 0], scheme.coords[:, 1]
    panels = []
    for i in range(args.num):
        sparse = np.zeros_like(x_u8[i])                 # 只保留锚点像素，其余填黑
        sparse[:, ys, xs] = x_u8[i][:, ys, xs]

        seed_i = scheme.seed(x_u8[i:i + 1] / 255.0)[0]  # (3, grid, grid)
        mosaic = np.repeat(np.repeat(seed_i, patch, axis=1), patch, axis=2)

        # δ ∈ [-eps, eps] → [0, 255]，中灰是 0
        dvis = ((d_int[i] / eps + 1.0) / 2.0 * 255.0).clip(0, 255)

        panels.append([x_u8[i], sparse, (mosaic * 255).round(),
                       dvis, xp_u8[i], xr_u8[i]])

        wrong = int((xr_u8[i] != x_u8[i]).sum())
        mse = float(((xr_u8[i].astype(np.float64) - x_u8[i]) ** 2).mean())
        psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
        print(f"  第 {i + 1} 张：恢复错误 {wrong}/{x_u8[i].size} 像素"
              f"（{wrong / x_u8[i].size * 100:.3f}%），恢复 PSNR "
              + ("∞（逐位无损）" if mse == 0 else f"{psnr:.2f} dB"))

    # ---------- 拼图 ----------
    s = max(1, args.scale)
    cell = size * s
    pad, head, foot = 6, 30, 26
    font, small = load_font(max(11, 13 * s // 1)), load_font(max(10, 12))

    W = pad + len(COLUMNS) * (cell + pad)
    H = head + args.num * (cell + pad) + foot
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    for c, name in enumerate(COLUMNS):
        x0 = pad + c * (cell + pad)
        draw.text((x0, head - 20), name, fill="black", font=small)

    for r in range(args.num):
        for c in range(len(COLUMNS)):
            img = to_img(panels[r][c].astype(np.uint8))
            if s > 1:
                img = img.resize((cell, cell), Image.NEAREST)   # 锚点是单像素，不能插值
            canvas.paste(img, (pad + c * (cell + pad), head + r * (cell + pad)))

    total = x_u8.size
    caption = (f"m={scheme.m} ({scheme.m / size**2 * 100:.2f}% of pixels)  |  "
               f"eps={eps}/255  |  overflow {overflow / total * 100:.3f}%  |  "
               f"anchors bit-exact in Protected: "
               f"{np.array_equal(x_u8[:, :, ys, xs], xp_u8[:, :, ys, xs])}")
    draw.text((pad, H - foot + 6), caption, fill="black", font=small)

    out = args.out or args.checkpoint.parent / "pipeline.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"\n已保存 {out}（{W}×{H}）")

    # ---------- 局部放大 ----------
    # 锚点是散落的单像素，缩略图上根本看不见。裁中心一小块放大，
    # 才看得清「哪些像素被选中」「马赛克的块结构」「δ 的高频纹理」
    if args.zoom > 0:
        n = min(args.zoom, size)
        o = (size - n) // 2
        zs = max(1, 384 // n)                       # 放大到约 384 像素宽
        zcell = n * zs
        ZW = pad + len(COLUMNS) * (zcell + pad)
        ZH = head + args.num * (zcell + pad) + foot
        zcanvas = Image.new("RGB", (ZW, ZH), "white")
        zdraw = ImageDraw.Draw(zcanvas)
        for c, name in enumerate(COLUMNS):
            zdraw.text((pad + c * (zcell + pad), head - 20), name, fill="black", font=small)
        for r in range(args.num):
            for c in range(len(COLUMNS)):
                crop = panels[r][c].astype(np.uint8)[:, o:o + n, o:o + n]
                zcanvas.paste(to_img(crop).resize((zcell, zcell), Image.NEAREST),
                              (pad + c * (zcell + pad), head + r * (zcell + pad)))
        zdraw.text((pad, ZH - foot + 6),
                   f"center {n}x{n} crop, {zs}x nearest-neighbour zoom  |  "
                   f"1 anchor per {patch}x{patch} block", fill="black", font=small)
        zout = out.with_name(out.stem + "_zoom" + out.suffix)
        zcanvas.save(zout)
        print(f"已保存 {zout}（{ZW}×{ZH}）—— 看得清锚点和马赛克结构")


if __name__ == "__main__":
    main()
