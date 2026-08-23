"""δ 的频谱诊断：扰动的能量落在哪个频段，本方案与天花板配置差在哪。

不训练、不评估，纯离线分析。单卡几分钟，CPU 上也能跑。

## 起因

原假设来自文献：**ViT 的自注意力近似低通滤波器，卷积近似高通滤波器**
（Park & Kim, *How Do Vision Transformers Work?*, ICLR 2022）。若我们的 δ 高频
占主导，CNN 57.10% / ViT 9.32% 这个劈叉就多一重解释。

## 已在 Caltech-256（256 张，本地 CPU）上跑过的结果

**原假设不成立。** 天花板（干净图输入）的 δ 反而略偏高频：

| 配置 | δ RMS | r50 | ≤7 | ≤28 | >28 |
|---|---|---|---|---|---|
| 白噪声参照 | — | 89 | 0.4% | 5.1% | 94.9% |
| 干净图参照（去均值） | — | 2 | 75.5% | 92.5% | 7.5% |
| 本方案（种子输入） | 0.03535 | 37 | 8.6% | 40.4% | 59.6% |
| 天花板（干净图输入） | 0.03366 | 41 | 7.8% | 37.6% | 62.4% |

顺带确认的两条：**量化对频谱毫无影响**；**掩码不是高频来源**（只精确拿掉
6.25% 的能量，谱形轻微右移）。

**但发现了别的东西**：看谱峰而非累计量，本方案在 r = 224/patch 处有个尖峰 ——
最近邻上采样把马赛克块边界印进了 δ。四个 patch 值全部命中预测（14/28/56/112），
m=3136 时峰高 7.4 倍、占总能量约 14%。天花板配置用同一套掩码只有 1.4 倍，
所以不是掩码造成的。

还看到 m=196 的 δ 几乎就是白噪声（r50=112），种子信息不够时生成器画不出结构。

⚠️ 上述数字是在 **Caltech-256** 上测的（本地没有 ImageNet-100），有域偏移。
本脚本就是拿去训练机上用 ImageNet-100 复核的。

## 频率刻度（cycles/image，224×224 上 Nyquist = 112）

| 刻度 | 值 | 含义 |
|---|---|---|
| ViT token 栅格 | 7 | ViT-B/16 切成 14×14 个 token，token 之间能表达的最高频率。更高的成分只存在于 patch 内部 |
| 种子可编码上限 | 224/patch/2 | 种子是 (224/patch)² 的栅格，其 Nyquist。超过它的 δ 不可能由图像内容决定 |
| 马赛克栅格 | 224/patch | 最近邻上采样的块边界基频，伪影就在这里 |

固定刻度 7 / 28 / 56 用于跨 run 横向比较；与 patch 相关的两个在每个 run 单独报。

## 用法

    # 主对照：本方案 vs 天花板
    python scripts/probe_spectrum.py \
        --checkpoint outputs/runs/anchor_dino-mae_m3136_eps10_bs32_.../last.pth \
        --checkpoint outputs/runs/anchor_dino-mae_m3136_eps10_imagein_.../last.pth \
        --data data/imagenet100/validation

    # m 消融那四个 run，验证峰位 = 224/patch
    python scripts/probe_spectrum.py --checkpoint <m196> --checkpoint <m784> \
        --checkpoint <m3136> --checkpoint <m12544> --data data/imagenet100/validation

锚点参数从每个 checkpoint 同目录的 env.json 读，与 evaluate.py 一致 ——
必须与训练时完全一致，否则种子对不上。

数据集用哪个 split 都行，但**所有 checkpoint 必须用同一批图**（脚本已保证：
图只抽一次，所有 run 共用）。建议 validation，与 evaluate.py 对齐。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Windows 控制台默认 GBK，输出里的 δ / Δ / ✅ 会直接抛 UnicodeEncodeError。
# 本项目之前已经被 GBK 坑过一次（m784 那份 eval.json）。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme, quantize  # noqa: E402
from anchor_data import create_dataloader  # noqa: E402
from anchor_generator import AnchorGenerator, rms_cap_from  # noqa: E402
from dsva_utils import set_seed  # noqa: E402

# 跨 run 横向比较用的固定刻度
LANDMARKS = [
    (7, "ViT token 栅格 (14×14)"),
    (28, "56×56 种子的 Nyquist"),
    (56, "半 Nyquist"),
]


def load_env(ckpt_path: Path) -> dict:
    """读 checkpoint 同目录的 env.json —— 锚点参数必须与训练时一致。"""
    env_path = ckpt_path.parent / "env.json"
    if not env_path.exists():
        raise SystemExit(f"找不到 {env_path}，无法确定锚点参数")
    with open(env_path, encoding="utf-8") as f:
        return json.load(f)


def build_generator(ckpt_path: Path, env: dict, device, scheme):
    gen = AnchorGenerator(
        eps=env["eps"] / 255.0,
        patch=env["patch"],
        tanh_temp=env.get("tanh_temp", 1.0),
        input_mode=env.get("gen_input", "seed"),
        upsample=env.get("upsample", "nearest"),
        coord=env.get("coord", "none"), coord_source=scheme,
        global_branch=env.get("global_branch", False),
        # ⚠️ 开了硬 PSNR 约束时，下面标着 "raw" 的那一档其实已经掩码+缩放过了
        rms_cap=rms_cap_from(env), mask_source=scheme,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()          # ⚠️ 残差块里有 Dropout(0.5)，训练模式会污染 δ
    return gen, ckpt.get("step")


def radial_bins(size: int):
    """每个 FFT 频点到中心的距离（取整），以及需要的分箱数。

    分箱一直开到对角线（≈1.41×Nyquist），**不截断**。截掉四角看似干净，
    但那部分能量会从分母里消失，把低频占比虚高。
    """
    c = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    rbin = np.rint(r).astype(np.int64)
    return rbin, int(rbin.max()) + 1


def radial_power(delta, rbin, nbin, window):
    """(B,3,H,W) 的 δ → 长度 nbin 的径向功率谱（对批和通道求和）。

    每个半径上是**该环带的总功率**（不是平均），因为要问的是「多少能量落在
    这个频段」，而环带面积随半径增长本就该被计入。
    """
    x = np.asarray(delta, dtype=np.float64)
    if window is not None:
        x = x * window
    f = np.fft.fftshift(np.fft.fft2(x, axes=(-2, -1)), axes=(-2, -1))
    p = (f.real ** 2 + f.imag ** 2).sum(axis=(0, 1))
    return np.bincount(rbin.ravel(), weights=p.ravel(), minlength=nbin)[:nbin]


def summarize(spec: np.ndarray) -> dict:
    """径向功率谱 → 累计能量占比 + 中位频率 r50。"""
    total = spec.sum()
    if total <= 0:
        return {"r50": -1, "cum": {}, "high_frac": float("nan")}
    cum = np.cumsum(spec / total)
    last = len(cum) - 1
    return {
        "r50": int(np.searchsorted(cum, 0.5)),
        "cum": {str(r): float(cum[min(r, last)]) for r, _ in LANDMARKS},
        "high_frac": float(1.0 - cum[min(28, last)]),
    }


def peak_analysis(spec: np.ndarray, r_pred: int, half: int = 6) -> dict:
    """量化 r_pred 处的尖峰：实测峰位、峰高（相对局部基线）、超出基线的能量占比。

    基线取峰两侧窗口外缘的中位数做线性插值 —— 直接用全局平均会把宽带能量
    也算成尖峰。
    """
    n = len(spec)
    lo, hi = max(r_pred - half, 4), min(r_pred + half, n - 4)
    if hi <= lo:
        return {"r_pred": r_pred, "r_peak": -1, "height": float("nan"),
                "energy_frac": float("nan")}
    a = float(np.median(spec[lo - 4:lo]))
    b = float(np.median(spec[hi:hi + 4]))
    base = np.linspace(a, b, hi - lo)
    excess = float(np.clip(spec[lo:hi] - base, 0, None).sum())

    # 实测峰位只在预测点 ±3 里找，避免抓到别处更高的宽带峰
    plo, phi = max(r_pred - 3, 1), min(r_pred + 4, n)
    r_peak = plo + int(spec[plo:phi].argmax())
    ref = float(np.median(np.concatenate(
        [spec[max(r_peak - 10, 1):max(r_peak - 3, 2)], spec[r_peak + 4:r_peak + 11]])))
    return {
        "r_pred": r_pred,
        "r_peak": r_peak,
        "height": float(spec[r_peak] / ref) if ref > 0 else float("nan"),
        "energy_frac": excess / float(spec.sum()),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="δ 的径向频谱诊断")
    p.add_argument("--checkpoint", action="append", required=True,
                   help="可重复，每个 checkpoint 一条曲线。所有 run 共用同一批图")
    p.add_argument("--data", type=str, required=True,
                   help="ImageFolder 目录，建议 data/imagenet100/validation")
    p.add_argument("--num-images", type=int, default=512,
                   help="谱估计收敛得很快，512 已足够；调大只是让曲线更平滑")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="抽哪些图，固定以便复现")
    p.add_argument("--device", type=str, default=None,
                   help="默认自动选 cuda（可用时）")
    p.add_argument("--no-window", action="store_true",
                   help="关掉 Hann 窗。默认加窗抑制边界泄漏（否则会在坐标轴上拖出十字）")
    p.add_argument("--out", type=str, default="outputs/spectrum/spectrum.json")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"设备 {device}"
          + (f"（{torch.cuda.get_device_name(0)}）" if device.type == "cuda" else ""))

    # 图只抽一次，所有 checkpoint 共用 —— 否则比较的是数据不是模型
    loader = create_dataloader(
        args.data, size=224, augment=False, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=False,
        drop_last=False, seed=args.seed,
    )
    chunks, seen = [], 0
    for x, _ in loader:
        chunks.append(x)
        seen += x.shape[0]
        if seen >= args.num_images:
            break
    imgs = torch.cat(chunks)[:args.num_images]
    del chunks
    n_img = imgs.shape[0]
    print(f"取到 {n_img} 张图，尺寸 {tuple(imgs.shape[1:])}，来自 {args.data}")

    size = imgs.shape[-1]
    rbin, nbin = radial_bins(size)
    if args.no_window:
        window = None
    else:
        w1 = np.hanning(size)
        window = np.outer(w1, w1)[None, None, :, :]
    n_pix = n_img * 3 * size * size

    # ---- 两条参照基线 ----
    # 没有基线时「r50 = 37」不可解读：环带面积随半径增长，纯白噪声的能量也天然
    # 堆在高频。必须先知道白噪声落在哪，才知道 δ 是偏高还是偏低。
    results = {}
    rng = np.random.default_rng(args.seed)
    ref_white = rng.standard_normal(tuple(imgs.shape)).astype(np.float32)
    # 干净图逐图去均值再比：δ 天然零均值，图像有很大的直流分量（平均亮度），
    # 不去掉的话 DC 一项吃掉九成能量，参照线退化成 r50=1，没有信息量
    ref_image = imgs.numpy()
    ref_image = ref_image - ref_image.mean(axis=(-2, -1), keepdims=True)
    # 标签用 ASCII —— 中文在终端占两列而 len() 只算一个，会把表格撑歪
    for key, label, arr in (("__white__", "[ref] white noise (flat)", ref_white),
                            ("__image__", "[ref] clean images (1/f)", ref_image)):
        spec = np.zeros(nbin)
        for i in range(0, arr.shape[0], args.batch_size):
            spec += radial_power(arr[i:i + args.batch_size], rbin, nbin, window)
        s = summarize(spec)
        s["rms"] = float(np.sqrt((arr.astype(np.float64) ** 2).mean()))
        s["spectrum"] = spec.tolist()
        results[key] = {"label": label, "input_mode": "-",
                        "variants": {k: s for k in ("raw", "masked", "deployed")}}
    del ref_white, ref_image

    # ---- 逐 checkpoint ----
    for ck in args.checkpoint:
        ck_path = Path(ck)
        env = load_env(ck_path)
        # scheme 必须先建 —— coord 通道由它派生
        scheme = AnchorScheme(key=bytes.fromhex(env["key"]),
                              size=env["size"], patch=env["patch"])
        gen, step = build_generator(ck_path, env, device, scheme)
        index = scheme.torch_indices(device)
        mask_t = scheme.torch_mask(device)
        mode = env.get("gen_input", "seed")
        name = ck_path.parent.name
        print(f"\n=== {name}\n    输入={mode}  patch={env['patch']}  m={scheme.m}"
              f"  eps={env['eps']}  tau={env.get('tanh_temp', 1.0)}"
              f"  放大={env.get('upsample', 'nearest')}"
              f"  coord={env.get('coord', 'none')}"
              f"  gb={env.get('global_branch', False)}  step={step}")

        def deltas(x):
            """一批图 → (原始输出, 掩码后, 部署版)，都是 [0,1] 尺度的 numpy。"""
            with torch.no_grad():
                z = x if mode == "image" else scheme.seed(x, index=index)
                d_raw = gen(z)
                d_masked = d_raw * mask_t
            d_raw = d_raw.cpu().numpy()
            d_masked = d_masked.cpu().numpy()
            # 部署时 δ 量化到整数格，这里换回 [0,1] 尺度以便同量纲比较
            return d_raw, d_masked, quantize(d_masked, env["eps"]) / 255.0

        # 第一遍：三个变体的谱 + 部署版 δ 的跨图和
        acc = {k: np.zeros(nbin) for k in ("raw", "masked", "deployed")}
        energy = {k: 0.0 for k in acc}
        d_sum = np.zeros((1, 3, size, size), dtype=np.float64)
        for i in range(0, n_img, args.batch_size):
            x = imgs[i:i + args.batch_size].to(device)
            for k, d in zip(("raw", "masked", "deployed"), deltas(x)):
                acc[k] += radial_power(d, rbin, nbin, window)
                energy[k] += float((np.asarray(d, dtype=np.float64) ** 2).sum())
                if k == "deployed":
                    d_sum += np.asarray(d, dtype=np.float64).sum(axis=0, keepdims=True)

        entry = {"input_mode": mode, "patch": env["patch"], "m": scheme.m,
                 "step": step, "variants": {}}
        for k in ("raw", "masked", "deployed"):
            s = summarize(acc[k])
            s["rms"] = float(np.sqrt(energy[k] / n_pix))
            s["spectrum"] = acc[k].tolist()
            entry["variants"][k] = s

        # 第二遍：拆成「通用」δ̄ 和「逐图」Δ_i = δ_i − δ̄，分别看频谱。
        # δ̄ 就是 A/B/C 里的 B 组，A−C 的增益全部来自 Δ_i —— 它住在哪个频段？
        # 生成器是 eval 模式且输入固定，第二遍复现的 δ 与第一遍逐位相同，
        # 所以这里重算而不是把 δ 全存下来（大数据集上能省几个 GB）。
        d_bar = (d_sum / n_img).astype(np.float32)
        spec_res, e_res = np.zeros(nbin), 0.0
        for i in range(0, n_img, args.batch_size):
            x = imgs[i:i + args.batch_size].to(device)
            res = deltas(x)[2] - d_bar
            spec_res += radial_power(res, rbin, nbin, window)
            e_res += float((res.astype(np.float64) ** 2).sum())
        for k, spec, e, cnt in (("universal", radial_power(d_bar, rbin, nbin, window),
                                 float((d_bar.astype(np.float64) ** 2).sum()), 1),
                                ("per_image", spec_res, e_res, n_img)):
            s = summarize(spec)
            s["rms"] = float(np.sqrt(e / (cnt * 3 * size * size)))
            s["spectrum"] = spec.tolist()
            entry["variants"][k] = s
        e_total = energy["deployed"]
        entry["universal_energy_frac"] = float(
            (d_bar.astype(np.float64) ** 2).sum() * n_img / e_total)

        # 马赛克栅格伪影：预测峰位 = 224/patch
        entry["grid"] = peak_analysis(np.array(entry["variants"]["deployed"]["spectrum"]),
                                      size // env["patch"])
        entry["r_seed_nyquist"] = size // env["patch"] // 2
        results[name] = entry
        del gen

    # ================= 报告 =================
    print("\n" + "=" * 80)
    print("① 径向频谱（cycles/image；百分比 = 该频率以下的累计能量占比）")
    print("=" * 80)
    for variant, label in (("deployed", "部署版 δ（掩码 + 量化）← 这个是真正落盘的"),
                           ("masked", "掩码后 δ（未量化）"),
                           ("raw", "生成器原始输出（无掩码）"),
                           ("universal", "通用成分 δ̄（跨图平均，= A/B/C 的 B 组）"),
                           ("per_image", "逐图成分 Δ_i = δ_i − δ̄（A−C 的来源）")):
        print(f"\n--- {label}")
        header = f"{'run':<50}{'RMS':>9}{'r50':>5}"
        for r, _ in LANDMARKS:
            header += f"{'<=' + str(r):>8}"
        print(header + f"{'>28':>8}")
        for name, e in results.items():
            v = e["variants"].get(variant)
            if v is None:        # 参照基线没有通用/逐图之分
                continue
            row = f"{e.get('label', name)[:48]:<50}{v['rms']:>9.5f}{v['r50']:>5}"
            for r, _ in LANDMARKS:
                row += f"{v['cum'][str(r)] * 100:>7.1f}%"
            print(row + f"{v['high_frac'] * 100:>7.1f}%")

    print("\n" + "=" * 80)
    print("② 马赛克栅格伪影：最近邻上采样的块边界是否被印进 δ")
    print("   预测峰位 = 224/patch。命中即证实机制；天花板配置(image)是对照组")
    print("=" * 80)
    # 表头一律 ASCII：中文占两个显示列而 len() 只算一个，混用会把列对不齐
    print(f"{'run':<44}{'patch':>6}{'pred':>6}{'peak':>6}{'':>3}"
          f"{'height':>8}{'spike%':>10}{'univ%':>10}")
    for name, e in results.items():
        if name.startswith("__"):
            continue
        g = e["grid"]
        # 预测峰位落在 Nyquist（patch=2 时 224/2=112）上时，径向分箱在数组边缘
        # 只有残缺环带，峰会往内偏 1~2 格。那是分箱效应，不是机制不成立。
        tol = 2 if g["r_pred"] >= size // 2 else 1
        ok = "OK" if abs(g["r_peak"] - g["r_pred"]) <= tol else "--"
        print(f"{name[:42]:<44}{e['patch']:>6}{g['r_pred']:>6}{g['r_peak']:>6}{ok:>3}"
              f"{g['height']:>7.2f}x{g['energy_frac'] * 100:>9.2f}%"
              f"{e['universal_energy_frac'] * 100:>9.2f}%")

    print("\n刻度含义：")
    for r, desc in LANDMARKS:
        print(f"  {r:>3} cycles/image — {desc}")
    print("  r50    = 累计能量达到 50% 时的频率（越小越偏低频）")
    print("  pred   = 预测峰位 224/patch；peak = 实测峰位；差 ≤1 记 OK")
    print("  height = 峰值相对两侧局部基线的倍数")
    print("  spike% = 超出基线的那部分占总能量的比例")
    print("  univ%  = δ̄ 占总能量的比例（与训练日志 per_image_ratio 互为补数）")
    print(f"  注：pred 落在 Nyquist({size // 2}) 上时容差放宽到 2 —— 该处径向分箱只有"
          f"残缺环带，峰会内偏")
    if n_img < 256:
        print(f"  ⚠️ 只用了 {n_img} 张图。δ̄ 的样本均值会掺进逐图成分，univ% 约高估 "
              f"{100.0 / n_img:.1f} 个点；建议 ≥256 张")
    print("\n各 run 的种子 Nyquist（超过它的 δ 无法由图像内容决定）：")
    for name, e in results.items():
        if not name.startswith("__"):
            print(f"  {name[:52]:<54} r = {e['r_seed_nyquist']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"num_images": n_img, "seed": args.seed, "data": args.data,
                   "window": "hann" if window is not None else "none",
                   "landmarks": [r for r, _ in LANDMARKS], "runs": results},
                  f, indent=2)
    print(f"\n完整谱线（每个 run 每个变体的逐 bin 功率）已写入 {out}")


if __name__ == "__main__":
    main()
