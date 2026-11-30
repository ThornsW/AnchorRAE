#!/usr/bin/env python3
"""Protect one image, save it as PNG, read the PNG back and recover the image from it.

    python scripts/demo_protect_recover.py --checkpoint outputs/runs/<run>/last.pth \
        [--image photo.jpg] [--out-dir outputs/demo] [--device cpu]

Key, eps, patch size and generator settings are read from the env.json that training wrote
next to the checkpoint.

Protector: image -> 224x224 (Resize 256, CenterCrop 224) -> anchor seed -> integer delta
           -> protected = clip(image + delta) -> protected.png
Receiver:  protected.png -> anchor seed read from the protected image -> same generator
           -> delta' -> recovered = protected - delta'

The receiver never sees the original image or delta; they are used only for the final check:
delta' must equal delta value by value, and recovered pixels may differ from the original only
where image + delta was clipped to [0, 255].

Both ends must run on the same kind of device, in fp32, one image at a time. Delta comes from
floating-point convolutions; a different batch size, device or library build can move a value
that sits on a rounding boundary by one.

Without --image a synthetic test image is generated, so the demo needs no dataset.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anchor import recover  # noqa: E402
from anchor_data import build_transform  # noqa: E402
from protocol import fp32_mode, load_run  # noqa: E402
from recovery import apply_delta, deltas_from_u8  # noqa: E402


def synthetic_image(size: int = 224) -> np.ndarray:
    """Deterministic colour gradients, discs and a few near-white / near-black areas (H,W,3)."""
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    img = np.stack([0.15 + 0.7 * x, 0.2 + 0.6 * y, 0.5 + 0.4 * np.sin(6 * x + 4 * y)], -1)
    for cx, cy, r, c in [(0.3, 0.35, 0.18, (0.9, 0.3, 0.2)), (0.7, 0.6, 0.22, (0.2, 0.4, 0.9)),
                         (0.5, 0.85, 0.1, (1.0, 1.0, 1.0)), (0.85, 0.15, 0.08, (0.0, 0.0, 0.0))]:
        img[(x - cx) ** 2 + (y - cy) ** 2 < r ** 2] = c
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def to_chw(arr_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr_hwc.transpose(2, 0, 1).copy()).unsqueeze(0)


def save_png(t: torch.Tensor, path: Path) -> None:
    Image.fromarray(t[0].permute(1, 2, 0).numpy()).save(path, format="PNG")


def load_png(path: Path) -> torch.Tensor:
    with Image.open(path) as im:
        return to_chw(np.asarray(im.convert("RGB")))


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a.double() - b.double()).pow(2).mean().item()
    return math.inf if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "demo")
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    fp32_mode()
    device = torch.device(args.device)
    gen, scheme, cfg, step = load_run(args.checkpoint, device)
    if cfg["gen_input"] != "seed":
        raise SystemExit("this checkpoint takes the clean image as input and is not reversible")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.image:
        with Image.open(args.image) as im:
            x = (build_transform(cfg["size"])(im.convert("RGB")) * 255).round().to(torch.uint8).unsqueeze(0)
    else:
        x = to_chw(synthetic_image(cfg["size"]))
    save_png(x, args.out_dir / "input.png")

    # ---- protector
    d = deltas_from_u8(gen, scheme, x, device, batch_size=1)
    xp = apply_delta(x, d)
    save_png(xp, args.out_dir / "protected.png")

    # ---- receiver: only protected.png, the generator and the key
    xp_back = load_png(args.out_dir / "protected.png")
    d_back = deltas_from_u8(gen, scheme, xp_back, device, batch_size=1)
    xr = torch.from_numpy(recover(xp_back.numpy(), d_back.numpy().astype(np.int32), scheme.mask))
    save_png(xr, args.out_dir / "recovered.png")

    # ---- check, using the original only now
    raw = x.to(torch.int16) + d.to(torch.int16)
    clipped = (raw < 0) | (raw > 255)
    wrong = xr != x
    checks = {
        "PNG read back unchanged": torch.equal(xp_back, xp),
        "regenerated delta equals delta": torch.equal(d_back, d),
        "errors only at clipped values": torch.equal(wrong, clipped),
    }
    print(f"checkpoint {args.checkpoint} (step {step}), eps {cfg['eps']}/255, m = {scheme.m} anchors, "
          f"device {device}")
    print(f"protected PSNR {psnr(xp, x):.2f} dB; clipped values {int(clipped.sum())} of {x.numel()}; "
          f"recovered exactly {1 - wrong.float().mean().item():.4%} of values")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"files in {args.out_dir}: input.png, protected.png, recovered.png")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
