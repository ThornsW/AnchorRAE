"""第四章统一评估：攻击（A/B/C）、像素统计、真实恢复链路、恢复后 CER，一次跑完。

    # AnchorRAE（结果写进 checkpoint 同目录）
    python scripts/ch4/evaluate.py --checkpoint outputs/runs/<run>/last.pth \
        --manifest config/ch4/imagenet100_eval.txt

    # SRAE
    python scripts/ch4/evaluate.py --method srae \
        --srae-g checkpoints/srae/caltech256_repro_s42/netG_epoch_150_1.pth \
        --srae-r checkpoints/srae/caltech256_repro_s42/netR_epoch_150_1.pth \
        --manifest config/ch4/caltech256_eval.txt --out-dir outputs/runs/srae_caltech256_repro_s42

输出 `eval_ch4.json`（汇总）和 `eval_ch4_per_image.npz`（逐图、逐目标），不覆盖旧的
`eval_ssl.json`。全程 fp32（关 TF32）。

## 各组

| 组 | 含义 |
|---|---|
| A | 每张图配自己的 δ（SRAE 为它的保护图） |
| B | 所有图配 δ 的平均，只作退化诊断，不是通用扰动基线 |
| C0..C4 | 同一批 δ 按置换种子 0..4 错配，没有图拿回自己的 δ；置换种子与抽样种子分开 |
| R | 真实恢复链路得到的恢复图，ASR 即恢复后的 CER |

kNN 底库是同一批干净图，排除查询自身（k=20，T=0.07），标签用数据集内部类别。
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import derangement  # noqa: E402
from protocol import fp32_mode, load_run, manifest_loader  # noqa: E402
from recovery import (anchor_recovery, deltas_from_u8, image_pair_stats,  # noqa: E402
                      pixel_stats, png_roundtrip, recovery_summary)
from ssl_eval import SSL_ENCODERS, ssl_detailed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["anchorrae", "srae"], default="anchorrae")
    p.add_argument("--checkpoint", type=Path, help="AnchorRAE 的 last.pth")
    p.add_argument("--srae-g", type=Path, help="SRAE 生成器权重")
    p.add_argument("--srae-r", type=Path, help="SRAE 恢复网络权重")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=str, default=None, help="覆盖清单里的数据路径")
    p.add_argument("--out-dir", type=Path, default=None, help="默认为 checkpoint 所在目录")
    p.add_argument("--perm-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--gen-batch", type=int, default=64, help="读图与 SRAE 保护的批大小")
    p.add_argument("--delta-batch", type=int, default=1,
                   help="保护端生成 AnchorRAE δ 的批大小。两端都逐张生成：GPU 上换批大小，"
                        "浮点结果会有极小差别，少数值在取整边界翻 1，恢复就不再逐位一致")
    p.add_argument("--regen-batch", type=int, default=1, help="接收端重生成 δ 的批大小")
    p.add_argument("--ssl-batch", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--targets", nargs="+", default=list(SSL_ENCODERS))
    p.add_argument("--no-recovery", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="只取清单前 N 张（调试用）")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def git_sha() -> str | None:
    """代码版本。优先读打包发往训练机时写入的 CODE_VERSION（打包脚本不在公开仓库中） —— 训练机上的代码是解压覆盖的，
    那边仓库自己的 Git HEAD 是旧版本，不能用。"""
    f = ROOT / "CODE_VERSION"
    if f.exists():
        return f.read_text(encoding="utf-8").strip()
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def load_images(loader, limit: int):
    imgs, labels, total = [], [], 0
    for x, y in loader:
        imgs.append((x * 255.0).round().to(torch.uint8))
        labels.append(y)
        total += len(x)
        if limit and total >= limit:
            break
    imgs, labels = torch.cat(imgs), torch.cat(labels)
    return (imgs[:limit], labels[:limit]) if limit else (imgs, labels)


def mean_delta(d: torch.Tensor) -> torch.Tensor:
    """B 组：δ 的数据集平均，在整数域重新取整。分块累加，避免一次转成 6 GB 的浮点。"""
    s = torch.zeros(d.shape[1:], dtype=torch.float64)
    for i in range(0, len(d), 256):
        s += d[i:i + 256].double().sum(0)
    return (s / len(d)).round().to(torch.int8).unsqueeze(0)


def mean_over_targets(ssl: dict) -> dict:
    names = list(ssl)
    variants = [k for k in ssl[names[0]] if k != "clean_acc"]
    out = {"clean_err": float(np.mean([1 - ssl[n]["clean_acc"] for n in names]))}
    for v in variants:
        out[v] = {m: float(np.mean([ssl[n][v][m] for n in names]))
                  for m in ("asr", "asr_cond", "cos")}
    c = [v for v in variants if v.startswith("C")]
    if "A" in out and c:
        out["C_mean"] = {m: float(np.mean([out[v][m] for v in c])) for m in ("asr", "asr_cond", "cos")}
        out["A_minus_C"] = {m: out["A"][m] - out["C_mean"][m] for m in ("asr", "asr_cond")}
    return out


def main():
    args = parse_args()
    fp32_mode()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    if args.method == "anchorrae" and not args.checkpoint:
        raise SystemExit("--method anchorrae 需要 --checkpoint")
    if args.method == "srae" and not (args.srae_g and args.srae_r and args.out_dir):
        raise SystemExit("--method srae 需要 --srae-g、--srae-r 和 --out-dir")
    out_dir = args.out_dir or args.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    loader, minfo = manifest_loader(args.manifest, args.data_root, batch_size=args.gen_batch,
                                    num_workers=args.num_workers)
    imgs, labels = load_images(loader, args.limit)
    n = len(imgs)
    print(f"清单 {minfo['manifest']}：{n} 张，sha256 {minfo['manifest_sha256'][:16]}…")

    result = {"method": args.method, "git": git_sha(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              **minfo, "num_images": n, "limit": args.limit, "device": str(device),
              "fp32": True, "knn": {"k": 20, "temperature": 0.07, "exclude_self": True}}
    per_image: dict[str, np.ndarray] = {"labels": labels.numpy()}
    variants: dict[str, dict] = {}
    workdir, samples = out_dir / "_png_roundtrip", out_dir / "ch4_png_samples"

    if args.method == "anchorrae":
        gen, scheme, cfg, step = load_run(args.checkpoint, device)
        reversible = cfg["gen_input"] == "seed"
        result |= {"checkpoint": str(args.checkpoint), "step": step, "anchor": cfg,
                   "reversible": reversible}
        print(f"checkpoint step {step}，m = {scheme.m}，ε = {cfg['eps']}/255，"
              f"生成器输入 {cfg['gen_input']}{'（不可逆诊断对照）' if not reversible else ''}")

        d = deltas_from_u8(gen, scheme, imgs, device, args.delta_batch)
        variants["A"] = {"images": imgs, "deltas": d}
        variants["B"] = {"images": imgs, "deltas": mean_delta(d)}
        perms = {}
        for s in args.perm_seeds:
            perm = derangement(n, seed=s)                 # 内部已断言无不动点
            fixed = int((perm == torch.arange(n)).sum())
            perms[s] = fixed
            variants[f"C{s}"] = {"images": imgs, "deltas": d, "index": perm}
            per_image[f"perm/C{s}"] = perm.numpy().astype(np.int32)
        result["permutation"] = {"seeds": args.perm_seeds, "fixed_points": perms}

        result["pixel"] = {}
        for name, v in variants.items():
            stats, mse = pixel_stats(imgs, v["deltas"], v.get("index"))
            result["pixel"][name] = stats
            per_image[f"pixel/{name}/mse"] = mse.astype(np.float32)

        if reversible and not args.no_recovery:
            t = time.time()
            rec, xr, rmse = anchor_recovery(gen, scheme, imgs, d, device, workdir,
                                            batch_size=args.regen_batch, keep_dir=samples)
            rec["seconds"] = time.time() - t
            result["recovery"] = rec
            variants["R"] = {"images": xr, "deltas": None}
            per_image["recovery/mse"] = rmse.astype(np.float32)
            print(f"恢复核验：{'通过 ✅' if rec['verified'] else '失败 ❌'}  "
                  f"δ 不一致 {rec['delta_mismatch']}，误差位置≠截断位置 {rec['error_position_mismatch']}，"
                  f"恢复 PSNR {rec['recovery_psnr']:.2f} dB，逐值精确率 {rec['exact_value_ratio']:.4%}")
        del gen
    else:
        try:
            from srae.attack import load_srae, srae_protect, srae_recover
        except ImportError:
            raise SystemExit("SRAE code is not distributed with this repository (the upstream "
                             "code has no license). See THIRD_PARTY_NOTICES.md.")

        netG, netR = load_srae(args.srae_g, args.srae_r, device)
        result |= {"srae_g": str(args.srae_g), "srae_r": str(args.srae_r), "reversible": True}
        xp, clip_ratio = srae_protect(netG, imgs, device, args.gen_batch)
        xp_back = png_roundtrip(xp, workdir, keep_dir=samples)
        xr = srae_recover(netR, xp_back, device, args.regen_batch)
        prot, pmse, _ = image_pair_stats(imgs, xp_back, "protected_")
        diff = xp_back.to(torch.int16) - imgs.to(torch.int16)
        prot |= {"clip_ratio": clip_ratio,
                 "delta_rms": float(diff.float().pow(2).mean().sqrt()) / 255.0,
                 "linf_mean": float(diff.abs().flatten(1).amax(1).float().mean()) / 255.0}
        rec, rmse, _ = recovery_summary(imgs, xr)
        rec |= {"png_lossless": bool(torch.equal(xp, xp_back)), "regen_batch_size": args.regen_batch}
        result["pixel"] = {"A": prot}
        result["recovery"] = rec
        per_image["pixel/A/mse"] = pmse.astype(np.float32)
        per_image["recovery/mse"] = rmse.astype(np.float32)
        variants = {"A": {"images": xp_back, "deltas": None}, "R": {"images": xr, "deltas": None}}
        print(f"SRAE：保护 PSNR {prot['protected_psnr']:.2f} dB，恢复 PSNR {rec['recovery_psnr']:.2f} dB，"
              f"逐值精确率 {rec['exact_value_ratio']:.4%}")
        del netG, netR

    t = time.time()
    ssl, ssl_per = ssl_detailed(imgs, labels, variants, device, args.targets, args.ssl_batch)
    result["ssl"] = ssl
    result["ssl_mean"] = mean_over_targets(ssl)
    result["seconds"] = {"ssl": time.time() - t, "total": time.time() - t0}
    per_image |= ssl_per

    (out_dir / "eval_ch4.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    np.savez_compressed(out_dir / "eval_ch4_per_image.npz", **per_image)

    # ---- 屏幕摘要：普通 ASR ----
    vs = [v for v in ("A", "C_mean", "B", "R") if v in result["ssl_mean"]]
    print(f"\n{'目标':<18}{'干净错误':>9}" + "".join(f"{v:>9}" for v in vs)
          + (f"{'A−C':>9}" if "A_minus_C" in result["ssl_mean"] else ""))
    for name, r in ssl.items():
        cs = [r[k]["asr"] for k in r if k.startswith("C")]
        row = {"A": r.get("A", {}).get("asr"), "C_mean": np.mean(cs) if cs else None,
               "B": r.get("B", {}).get("asr"), "R": r.get("R", {}).get("asr")}
        print(f"{name:<18}{(1 - r['clean_acc']) * 100:8.2f}%"
              + "".join(f"{row[v] * 100:8.2f}%" for v in vs)
              + (f"{(row['A'] - row['C_mean']) * 100:+8.2f}" if cs else ""))
    m = result["ssl_mean"]
    print(f"{'平均':<18}{m['clean_err'] * 100:8.2f}%"
          + "".join(f"{m[v]['asr'] * 100:8.2f}%" for v in vs)
          + (f"{m['A_minus_C']['asr'] * 100:+8.2f}" if "A_minus_C" in m else ""))
    print(f"\n结果已写入 {out_dir / 'eval_ch4.json'}（用时 {result['seconds']['total'] / 60:.1f} 分钟）")


if __name__ == "__main__":
    main()
