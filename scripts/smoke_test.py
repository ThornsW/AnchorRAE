"""上传到训练机之前的本地冒烟测试。

不需要 GPU，不需要联网，几秒钟跑完。用假损失替代 DINO/MAE，所以不会触发
torch.hub 下载 —— 验证的是我们自己写的部分：锚点方案、生成器、掩码、指标、训练循环。

    python scripts/smoke_test.py
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme, protect, quantize, recover  # noqa: E402
from anchor_generator import AnchorGenerator, rms_cap_from  # noqa: E402
from anchor_trainer import AnchorTrainer  # noqa: E402
from diverse_input import InputDiversity  # noqa: E402
from metrics import adv_psnr, delta_stats, overflow_rate, recovery_psnr_bound  # noqa: E402

EPS_INT = 10
EPS = EPS_INT / 255
checks: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, ok))
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  —— {detail}" if detail else ""))


class DummyLoss(nn.Module):
    """冒充特征损失，避免加载 ViT。"""

    def forward(self, a, b):
        return torch.cosine_similarity(a.flatten(1), b.flatten(1)).mean()


class DummyLoss2(nn.Module):
    """第二路，换个形式，用来验双路。"""

    def forward(self, a, b):
        return -(a - b).pow(2).mean()


def _grad_flows(gen, z, mask) -> bool:
    """跑一次前反向，确认梯度能到达全局分支的参数。"""
    gen.train()
    (gen(z) * mask).abs().mean().backward()
    gs = [q.grad for q in gen.global_branch.parameters() if q.grad is not None]
    return bool(gs) and any(float(g.abs().sum()) > 0 for g in gs)


def _raises(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


def dataloader_is_seeded() -> tuple[bool, str]:
    """建一个临时的 ImageFolder，验证同一个 seed 抽到的是同一批图。

    评估只取前 N 张，抽图顺序不定的话两次结果会差约 0.5 个百分点 —— 论文里的数字
    必须能复现，所以这条要守住。每张图填一个唯一的常数值，用均值当指纹认图。
    """
    import tempfile

    import numpy as np
    from PIL import Image

    from anchor_data import create_dataloader

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for c in range(2):
            (root / f"{c:03d}_cls").mkdir()
            for i in range(8):
                value = c * 100 + i * 10          # 每张图一个唯一灰度值
                Image.fromarray(np.full((64, 64, 3), value, dtype=np.uint8)).save(
                    root / f"{c:03d}_cls" / f"{i}.png")

        def order(seed: int) -> torch.Tensor:
            loader = create_dataloader(str(root), size=32, batch_size=4, num_workers=0,
                                       pin_memory=False, drop_last=False, seed=seed)
            return torch.cat([b.mean(dim=(1, 2, 3)) for b, _ in loader])

        a1, a2, b = order(1), order(1), order(2)

    same = torch.equal(a1, a2)
    differs = not torch.equal(a1, b)
    return same and differs, ("同 seed 同顺序 ✓，异 seed 异顺序 ✓" if same and differs
                              else f"同 seed 一致={same}，异 seed 不同={differs}")


def main() -> int:
    torch.manual_seed(0)
    scheme = AnchorScheme(key=bytes.fromhex("42" * 32), size=224, patch=16)
    gen = AnchorGenerator(eps=EPS, patch=16).eval()
    mask = scheme.torch_mask()
    index = scheme.torch_indices()
    x = torch.rand(4, 3, 224, 224)

    print("\n[1] 生成器")
    z = scheme.seed(x, index=index)
    with torch.no_grad():
        delta = gen(z) * mask
    check("种子形状", tuple(z.shape) == (4, 3, 14, 14), str(tuple(z.shape)))
    check("δ 形状", tuple(delta.shape) == x.shape, str(tuple(delta.shape)))
    check("δ 不越 ε 界", bool((delta.abs() <= EPS + 1e-6).all()),
          f"max |δ| = {delta.abs().max():.5f}, ε = {EPS:.5f}")

    print("\n[2] 掩码")
    ys, xs = scheme.coords[:, 0], scheme.coords[:, 1]
    check("掩码零点数 == m", int((mask == 0).sum()) == scheme.m, f"{scheme.m}")
    check("锚点处 δ 恒为 0", bool((delta[:, :, ys, xs] == 0).all()))

    print("\n[3] δ 只由种子决定（可逆性的前提）")
    with torch.no_grad():
        same = gen(z[:1].repeat(4, 1, 1, 1)) * mask
        twice = gen(z) * mask
    check("同种子 → 同 δ", torch.equal(delta, twice))
    check("相同种子逐图占比为 0",
          delta_stats(same)["per_image_ratio"] < 1e-6,
          f"{delta_stats(same)['per_image_ratio']:.2e}")
    check("不同种子逐图占比 > 0",
          delta_stats(delta)["per_image_ratio"] > 1e-4,
          f"{delta_stats(delta)['per_image_ratio']:.4f}（未训练时的基线）")

    print("\n[4] 保护 / 恢复往返（numpy 侧）")
    x_u8 = (x.numpy() * 255).astype("uint8")
    d_int = quantize(delta.numpy(), EPS_INT)
    xp, ov = protect(x_u8, d_int, scheme.mask)
    xr = recover(xp, d_int, scheme.mask)
    import numpy as np
    check("锚点像素未被改动",
          np.array_equal(x_u8[:, :, ys, xs], xp[:, :, ys, xs]))
    check("从 x_p 读出的种子与从 x 一致",
          np.array_equal(scheme.seed(x_u8 / 255.0), scheme.seed(xp / 255.0)))
    check("恢复错误数 == 溢出数", int((xr != x_u8).sum()) == ov,
          f"{ov} 个（{ov / x_u8.size * 100:.2f}%）")

    print("\n[5] 训练一步（单路）")
    gen.train()
    opt = torch.optim.Adam(gen.parameters(), lr=2e-4)
    tr = AnchorTrainer(gen, scheme, DummyLoss(), nn.Identity(), opt, torch.device("cpu"))
    v0, d0 = tr.step(x)
    grad = sum(p.grad.abs().sum().item() for p in gen.parameters() if p.grad is not None)
    opt.step()
    opt.zero_grad(set_to_none=True)
    loss1, _ = tr.forward(x)
    check("反向传播有梯度", grad > 0, f"梯度总量 {grad:.4f}")
    check("一步后损失下降", loss1.item() < v0[0],
          f"{v0[0]:.6f} → {loss1.item():.6f}")

    print("\n[5b] 双路：分别反向 == 合成一张图反向")
    # 两路各自 backward 后的梯度，必须与直接 sum().backward() 完全一致
    g2 = AnchorGenerator(eps=EPS, patch=16)
    g2.load_state_dict(gen.state_dict())
    g2.train()
    crits = [(0.5, DummyLoss()), (0.5, DummyLoss2())]
    t2 = AnchorTrainer(g2, scheme, crits, nn.Identity(),
                       torch.optim.SGD(g2.parameters(), lr=0), torch.device("cpu"))
    torch.manual_seed(7); t2.step(x)
    g_split = torch.cat([p.grad.flatten() for p in g2.parameters() if p.grad is not None])

    g2.zero_grad(set_to_none=True)
    torch.manual_seed(7)
    loss_joint, _ = t2.forward(x)
    loss_joint.backward()
    g_joint = torch.cat([p.grad.flatten() for p in g2.parameters() if p.grad is not None])
    rel = ((g_split - g_joint).norm() / g_joint.norm().clamp_min(1e-12)).item()
    check("两种反向方式梯度一致", rel < 1e-4, f"相对差 {rel:.2e}")
    eval_loss, eval_delta = tr.eval_probe(x)
    check("eval 模式探针可用", isinstance(eval_loss, float),
          f"train {loss1.item():.6f} vs eval {eval_loss:.6f}")
    # Dropout 只在训练模式生效，所以训练模式的逐图差异一定虚高
    r_train, r_eval = delta_stats(d0)["per_image_ratio"], delta_stats(eval_delta)["per_image_ratio"]
    check("训练模式的逐图占比虚高于 eval", r_train > r_eval,
          f"train {r_train:.4f} vs eval {r_eval:.4f} ← 差值就是 dropout 制造的假差异")

    print("\n[6] 指标")
    o = overflow_rate(x, d0)
    check("溢出率在 [0,1]", 0.0 <= o <= 1.0, f"{o * 100:.2f}%")
    check("PSNR 下界可算", recovery_psnr_bound(o, EPS) > 0,
          f"{recovery_psnr_bound(o, EPS):.2f} dB")

    print("\n[7] tanh 温度 τ")
    g_t1 = AnchorGenerator(eps=EPS, patch=16).eval()
    g_t4 = AnchorGenerator(eps=EPS, patch=16, tanh_temp=4.0).eval()
    check("默认 τ = 1.0 —— 在跑的实验和老 checkpoint 都不受影响", g_t1.tanh_temp == 1.0)
    check("τ 不进 state_dict，老 checkpoint 直接能加载",
          set(g_t4.state_dict()) == set(g_t1.state_dict()))
    g_t4.load_state_dict(g_t1.state_dict())      # 同一套权重，只差 τ
    with torch.no_grad():
        d_t1, d_t4 = g_t1(z) * mask, g_t4(z) * mask
    check("τ > 1 让 |δ| 变小（离饱和区更远）", bool(d_t4.abs().mean() < d_t1.abs().mean()),
          f"|δ| 均值 {d_t1.abs().mean():.5f} → {d_t4.abs().mean():.5f}")
    s1 = delta_stats(d_t1, eps=EPS)["saturation_eps"]
    s4 = delta_stats(d_t4, eps=EPS)["saturation_eps"]
    check("saturation_eps 跟着降", s4 <= s1, f"{s1:.4f} → {s4:.4f}")
    check("不传 eps 就没有 saturation_eps", "saturation_eps" not in delta_stats(d_t1))

    print("\n[7b] 干净图输入（诊断模式，不可逆）")
    g_img = AnchorGenerator(eps=EPS, patch=16, input_mode="image").eval()
    tr_img = AnchorTrainer(g_img, scheme, DummyLoss(), nn.Identity(),
                           torch.optim.SGD(g_img.parameters(), lr=0), torch.device("cpu"))
    with torch.no_grad():
        adv_img, d_img = tr_img.make_adv(x)
    check("吃 224×224 干净图不报错", tuple(d_img.shape) == x.shape, str(tuple(d_img.shape)))
    check("δ 仍不越 ε 界", bool((d_img.abs() <= EPS + 1e-6).all()),
          f"max |δ| = {d_img.abs().max():.5f}")
    check("锚点掩码照样生效", bool((d_img[:, :, ys, xs] == 0).all()))
    check("权重结构与 seed 模式一致（两种模式可比）",
          set(g_img.state_dict()) == set(gen.state_dict()))

    # 两种模式的本质区别：δ 依赖图像的哪些部分。改一个**非锚点**像素 ——
    # seed 模式必须纹丝不动（否则恢复端算不出同一个 δ，可逆性直接崩），
    # image 模式必须跟着变（否则它就没吃到多出来的信息，这个对照就白做了）
    anchors = {(int(a), int(b)) for a, b in scheme.coords}
    py, px = next((i, j) for i in range(224) for j in range(224) if (i, j) not in anchors)
    x2 = x.clone()
    x2[0, :, py, px] = 1.0 - x2[0, :, py, px]
    with torch.no_grad():
        d_seed2 = g_t1(scheme.seed(x2, index=index)) * mask
        d_img2 = g_img(x2) * mask
    check("seed 模式：改非锚点像素 δ 不变（可逆性的根基）", torch.equal(d_t1, d_seed2))
    check("image 模式：改非锚点像素 δ 会变（确实吃到了额外信息）",
          not torch.equal(d_img, d_img2))
    check("非法 input_mode 会报错",
          _raises(lambda: AnchorGenerator(eps=EPS, patch=16, input_mode="noise")))

    print("\n[7c] 种子放大方式（网格伪影的消融开关）")
    # patch=4 才是最优配置，也是频谱诊断里伪影最强的那档，所以这里用 4 而不是 16
    P = 4
    sch4 = AnchorScheme(key=bytes.fromhex("42" * 32), size=224, patch=P)
    idx4, mask4 = sch4.torch_indices(), sch4.torch_mask()
    z4 = sch4.seed(x, index=idx4)
    g_near = AnchorGenerator(eps=EPS, patch=P).eval()
    g_bili = AnchorGenerator(eps=EPS, patch=P, upsample="bilinear").eval()
    check("默认 nearest —— 老 checkpoint 和已有实验逐位不受影响",
          g_near.upsample == "nearest")
    check("upsample 不进 state_dict，老 checkpoint 直接能加载",
          set(g_bili.state_dict()) == set(g_near.state_dict()))
    g_bili.load_state_dict(g_near.state_dict())      # 同一套权重，只差放大方式
    with torch.no_grad():
        d_near, d_bili = g_near(z4) * mask4, g_bili(z4) * mask4
    check("bilinear 确实改变了 δ（开关真的接上了）", not torch.equal(d_near, d_bili))
    check("bilinear 的 δ 仍不越 ε 界", bool((d_bili.abs() <= EPS + 1e-6).all()),
          f"max |δ| = {d_bili.abs().max():.5f}")
    ys4, xs4 = sch4.coords[:, 0], sch4.coords[:, 1]
    check("锚点掩码照样生效", bool((d_bili[:, :, ys4, xs4] == 0).all()))

    # 可逆性的根基：δ 只能依赖锚点像素。改一个非锚点像素，δ 必须纹丝不动 ——
    # 否则恢复端算不出同一个 δ。换放大方式绝不能破坏这条。
    anchors4 = {(int(a), int(b)) for a, b in sch4.coords}
    qy, qx = next((i, j) for i in range(224) for j in range(224)
                  if (i, j) not in anchors4)
    x4 = x.clone()
    x4[0, :, qy, qx] = 1.0 - x4[0, :, qy, qx]
    with torch.no_grad():
        d_bili2 = g_bili(sch4.seed(x4, index=idx4)) * mask4
    check("bilinear 下改非锚点像素 δ 不变（可逆性未被破坏）",
          torch.equal(d_bili, d_bili2))

    # 这个开关存在的**唯一目的**：削掉周期 = patch 的网格伪影。在这里就量一次，
    # 免得花 40 分钟训练完才发现改动根本没起作用。
    #
    # ⚠️ 这里的生成器**没训练过**，随机权重传不动块边界，所以降幅只有零点几个
    # 百分点，看着很不起眼。别据此判断改动无效 —— 用训练好的 m=3136 权重实测是
    # 10.39% → 2.25%（峰高 5.87x → 1.98x），已经贴近掩码造成的地板 1.4%。
    # 本项断言只验证方向，不验证幅度。
    def grid_spike(d, patch):
        """δ 在 r = 224/patch 处超出局部基线的能量占比。"""
        import numpy as np
        a = d.detach().numpy().astype(np.float64)
        f = np.fft.fftshift(np.fft.fft2(a, axes=(-2, -1)), axes=(-2, -1))
        p = (f.real ** 2 + f.imag ** 2).sum(axis=(0, 1))
        c = a.shape[-1] // 2
        yy, xx = np.mgrid[0:a.shape[-2], 0:a.shape[-1]]
        rb = np.rint(np.sqrt((yy - c) ** 2 + (xx - c) ** 2)).astype(np.int64)
        spec = np.bincount(rb.ravel(), weights=p.ravel())
        r0 = a.shape[-1] // patch
        lo, hi = r0 - 6, r0 + 6
        base = np.linspace(np.median(spec[lo - 4:lo]), np.median(spec[hi:hi + 4]), hi - lo)
        return float(np.clip(spec[lo:hi] - base, 0, None).sum() / spec.sum())

    s_near, s_bili = grid_spike(d_near, P), grid_spike(d_bili, P)
    check(f"bilinear 削掉了 r={224 // P} 的网格伪影", s_bili < s_near,
          f"尖峰能量 {s_near * 100:.2f}% → {s_bili * 100:.2f}%")
    check("非法 upsample 会报错",
          _raises(lambda: AnchorGenerator(eps=EPS, patch=P, upsample="lanczos")))

    print("\n[7c2] 坐标条件通道（CoordConv）")
    sc4 = AnchorScheme(key=bytes.fromhex("42" * 32), size=224, patch=P)
    z4b = sc4.seed(x, index=sc4.torch_indices())
    g_c0 = AnchorGenerator(eps=EPS, patch=P).eval()
    g_co = AnchorGenerator(eps=EPS, patch=P, coord="offset", coord_source=sc4).eval()
    g_cf = AnchorGenerator(eps=EPS, patch=P, coord="full", coord_source=sc4).eval()
    check("默认 coord=none —— 老 checkpoint 和已有实验不受影响", g_c0.coord == "none")
    check("坐标通道由密钥派生，同密钥逐位相同",
          torch.equal(sc4.coord_channels("offset")[0],
                      AnchorScheme(key=bytes.fromhex("42" * 32), size=224,
                                   patch=P).coord_channels("offset")[0]))
    check("不同密钥给出不同偏移图（确实来自密钥）",
          not torch.equal(sc4.coord_channels("offset")[0],
                          AnchorScheme(key=bytes.fromhex("ab" * 32), size=224,
                                       patch=P).coord_channels("offset")[0]))
    check("坐标不进 state_dict（persistent=False，无冗余）",
          "coord_offset" not in g_co.state_dict())
    check("offset 首层吃 5 通道", g_co.block1[1].in_channels == 5,
          f"{g_co.block1[1].in_channels}")
    check("full 首层吃 7 通道", g_cf.block1[1].in_channels == 7,
          f"{g_cf.block1[1].in_channels}")
    with torch.no_grad():
        d_c0, d_co = g_c0(z4b) * mask4, g_co(z4b) * mask4
    check("coord 确实改变了 δ（开关接上了）", not torch.equal(d_c0, d_co))
    check("δ 仍不越 ε 界", bool((d_co.abs() <= EPS + 1e-6).all()),
          f"max |δ| = {d_co.abs().max():.5f}")
    # 可逆性的根基：δ 只能依赖种子。坐标是常量，不该引入对非锚点像素的依赖
    with torch.no_grad():
        d_co2 = g_co(sc4.seed(x4, index=sc4.torch_indices())) * mask4
    check("coord 下改非锚点像素 δ 不变（可逆性未被破坏）", torch.equal(d_co, d_co2))
    check("coord 与 image 输入不兼容时报错",
          _raises(lambda: AnchorGenerator(eps=EPS, patch=P, coord="offset",
                                          coord_source=sc4, input_mode="image")))
    check("忘传 coord_source 会报错",
          _raises(lambda: AnchorGenerator(eps=EPS, patch=P, coord="offset")))
    check("非法 coord 会报错",
          _raises(lambda: AnchorGenerator(eps=EPS, patch=P, coord="polar",
                                          coord_source=sc4)))

    print("\n[7c3] 瓶颈全局分支")
    g_gb = AnchorGenerator(eps=EPS, patch=P, global_branch=True).eval()
    n_base = sum(q.numel() for q in g_c0.parameters())
    n_gb = sum(q.numel() for q in g_gb.parameters())
    check("默认关闭 —— 老 checkpoint 不受影响", g_c0.global_branch is None)
    check("参数量增加约 22%", 0.15 < n_gb / n_base - 1 < 0.30,
          f"{n_base:,} → {n_gb:,} ({n_gb / n_base - 1:+.1%})")
    check("池化到 14×14 = ViT-B/16 的 token 数", g_gb.global_branch.tokens == 14)
    check("输出 1×1 卷积零初始化",
          bool((g_gb.global_branch.out.weight == 0).all()
               and (g_gb.global_branch.out.bias == 0).all()))
    # 这一项是零初始化的全部意义：训练起点与不加这条支路**逐位相同**
    g_gb.load_state_dict(g_c0.state_dict(), strict=False)
    with torch.no_grad():
        d_gb = g_gb(z4b) * mask4
    check("零初始化 → 起点与不加分支逐位相同（新分支必须自己挣出贡献）",
          torch.equal(d_c0, d_gb),
          f"最大差 {(d_c0 - d_gb).abs().max():.2e}")
    # 分支一旦非零就必须真的起作用，否则等于白加
    with torch.no_grad():
        g_gb.global_branch.out.weight.normal_(0, 0.02)
        d_gb2 = g_gb(z4b) * mask4
    check("分支权重非零后 δ 确实改变（不是死代码）", not torch.equal(d_c0, d_gb2))
    check("梯度能穿过全局分支",
          _grad_flows(AnchorGenerator(eps=EPS, patch=P, global_branch=True), z4b, mask4))

    print("\n[7d] 输入多样性 DI（只作用于损失路径）")
    import torch.nn.functional as F
    di_none, di_rs, di_sh = (InputDiversity("none"), InputDiversity("resize", prob=1.0),
                             InputDiversity("shift", prob=1.0, max_shift=16))
    check("默认 none —— 老 run 和在跑的实验都不受影响", not di_none.enabled)
    check("none 是彻底的空操作（同一个对象，连拷贝都不做）",
          di_none.apply(x, di_none.sample(224)) is x)
    check("非法 mode 会报错", _raises(lambda: InputDiversity("blur")))

    # 这一项是 DI 存在的前提：它绝不能改变 δ，否则可逆性就毁了
    def mk(div):
        g = AnchorGenerator(eps=EPS, patch=16)
        g.load_state_dict(gen.state_dict())
        g.eval()
        return AnchorTrainer(g, scheme, DummyLoss(), nn.Identity(),
                             torch.optim.SGD(g.parameters(), lr=0),
                             torch.device("cpu"), diversity=div)
    t0, t1 = mk(None), mk(di_rs)
    with torch.no_grad():
        a0, d_0 = t0.make_adv(x)
        a1, d_1 = t1.make_adv(x)
    check("开 DI 后 δ 逐位不变（可逆性的根基）", torch.equal(d_0, d_1))
    check("开 DI 后受保护图逐位不变", torch.equal(a0, a1))
    check("开 DI 后 eval_probe 也不施加变换（日志数可横向比）",
          torch.equal(t1.eval_probe(x)[1], t0.eval_probe(x)[1]))

    # 但梯度必须不同 —— 否则开关根本没接上
    for t in (t0, t1):
        t.generator.train()
        t.optimizer.zero_grad(set_to_none=True)
        t.step(x)
    g0 = torch.cat([p.grad.flatten() for p in t0.generator.parameters() if p.grad is not None])
    g1 = torch.cat([p.grad.flatten() for p in t1.generator.parameters() if p.grad is not None])
    check("开 DI 后生成器收到的梯度确实变了（开关接上了）", not torch.allclose(g0, g1))
    check("梯度仍然非零、有限", bool(g1.abs().sum() > 0 and torch.isfinite(g1).all()))

    # 两个变体对高频的处理是相反的 —— 这正是同时跑它们的理由
    def hi_frac(t):
        f = torch.fft.fftshift(torch.fft.fft2(t.double()), dim=(-2, -1))
        pw = (f.real ** 2 + f.imag ** 2).sum(dim=(0, 1))
        c = pw.shape[-1] // 2
        yy, xx = torch.meshgrid(torch.arange(pw.shape[0]), torch.arange(pw.shape[1]),
                                indexing="ij")
        r = ((yy - c) ** 2 + (xx - c) ** 2).sqrt()
        return float(pw[r > 28].sum() / pw.sum())
    noise = torch.randn(1, 3, 224, 224) * 0.04
    h0 = hi_frac(noise)
    h_rs = hi_frac(di_rs.apply(noise, di_rs.sample(224)))
    h_sh = hi_frac(di_sh.apply(noise, di_sh.sample(224)))
    check("resize 会削掉高频（这是它的已知风险）", h_rs < h0 - 0.01,
          f"高频占比 {h0:.3f} → {h_rs:.3f}")
    check("shift 基本保住频谱（所以两个变体要一起跑）", abs(h_sh - h0) < 0.02,
          f"高频占比 {h0:.3f} → {h_sh:.3f}")

    print("\n[7e] PSNR 约束（硬缩放 / 软惩罚）")
    TGT = 28.0
    CAP = 10.0 ** (-TGT / 20.0)
    check("默认关闭 —— 老 checkpoint 和已有实验逐位不受影响",
          rms_cap_from({}) == 0.0 and AnchorGenerator(eps=EPS, patch=16).rms_cap == 0.0)
    check("soft 模式不产生 rms_cap（δ 的生成方式不变，评估无需读回）",
          rms_cap_from({"psnr_target": TGT, "psnr_mode": "soft"}) == 0.0)
    check("hard 模式换算正确：28 dB → RMS 0.0398",
          abs(rms_cap_from({"psnr_target": TGT, "psnr_mode": "hard"}) - CAP) < 1e-9,
          f"{CAP:.4f}")
    check("rms_cap > 0 却不传 mask_source 会报错",
          _raises(lambda: AnchorGenerator(eps=EPS, patch=16, rms_cap=CAP)))

    # ⚠️ 这里的生成器**没训练过**，随机权重下 tanh 还在原点附近，δ 的 RMS 只有
    # 1e-3 量级 —— 拿 28 dB 去卡它根本卡不住，测了个寂寞。所以上限改成从这批 δ
    # 自己的 RMS 反推，保证约束一定绑定。真实训练里 ε=16 的 RMS 是 0.0555，
    # 28 dB 对应 0.0398，确实是绑定的。
    EPS16 = 16 / 255
    g_free = AnchorGenerator(eps=EPS16, patch=16).eval()
    with torch.no_grad():
        d_free = g_free(z) * mask
    rms_free = d_free.flatten(1).pow(2).mean(1).sqrt()
    CAP_T = float(rms_free.min()) * 0.5             # 一定绑定
    TGT_T = -20.0 * math.log10(CAP_T)
    g_cap = AnchorGenerator(eps=EPS16, patch=16, rms_cap=CAP_T, mask_source=scheme).eval()
    g_cap.load_state_dict(g_free.state_dict())       # 同一套权重，只差约束
    check("rms_cap 不进 state_dict，老 checkpoint 直接能加载",
          set(g_cap.state_dict()) == set(g_free.state_dict()))
    with torch.no_grad():
        d_cap = g_cap(z) * mask
    rms_cap_v = d_cap.flatten(1).pow(2).mean(1).sqrt()
    check("约束确实绑定（每张图都被缩了，否则下面几项测了个寂寞）",
          bool((rms_free > CAP_T).all()), f"RMS {rms_free.mean():.5f} > {CAP_T:.5f}")
    check("硬约束把每张图的 RMS 都压到上限内", bool((rms_cap_v <= CAP_T + 1e-9).all()),
          f"max RMS {rms_cap_v.max():.6f} ≤ {CAP_T:.6f}")
    check("受保护图 PSNR 达标（截断只会让误差更小，所以是有保证的下界）",
          adv_psnr(x, d_cap) >= TGT_T, f"{adv_psnr(x, d_cap):.2f} dB ≥ {TGT_T:.2f} dB")
    check("硬约束是整体缩放，不改变 δ 的方向（形状由训练去学，不是这一步定的）",
          torch.allclose(torch.nn.functional.cosine_similarity(
              d_free.flatten(1), d_cap.flatten(1)), torch.ones(d_free.shape[0]), atol=1e-5))
    check("锚点掩码照样生效（可逆性的前提）",
          bool((d_cap[:, :, scheme.coords[:, 0], scheme.coords[:, 1]] == 0).all()))

    # 可逆性的根基：δ 只能依赖锚点像素。RMS 是**逐图**算的，所以不会把别的图的
    # 信息混进来；但万一写成整批共享一个 scale，这条就会挂 —— 这项守的就是它。
    anchors_all = {(int(a), int(b)) for a, b in scheme.coords}
    py, px = next((i, j) for i in range(224) for j in range(224)
                  if (i, j) not in anchors_all)
    xq = x.clone()
    xq[0, :, py, px] = 1.0 - xq[0, :, py, px]
    with torch.no_grad():
        d_cap2 = g_cap(scheme.seed(xq, index=index)) * mask
    check("硬约束下改非锚点像素 δ 不变（可逆性未被破坏）", torch.equal(d_cap, d_cap2))
    with torch.no_grad():
        d_single = g_cap(z[:1])
        d_batch = g_cap(z)[:1]
    check("缩放是逐图的，不受同批其他图影响", torch.allclose(d_single, d_batch, atol=1e-6))

    # 软约束：δ 逐位不变，但梯度必须变。目标同样要按实际 δ 反推才卡得住。
    def mk_psnr(target):
        g = AnchorGenerator(eps=EPS16, patch=16)
        g.load_state_dict(g_free.state_dict())
        g.eval()                    # 不切 eval 的话 dropout 会让 δ 每次都不同
        return AnchorTrainer(g, scheme, DummyLoss(), nn.Identity(),
                             torch.optim.SGD(g.parameters(), lr=0),
                             torch.device("cpu"), psnr_target=target)
    TGT_S = adv_psnr(x, d_free) + 6.0      # 比现状严 6 dB → 一定超标
    ts0, ts1 = mk_psnr(0.0), mk_psnr(TGT_S)
    check("psnr_target=0 时 mse_target 为 0（彻底的空操作）", ts0.mse_target == 0.0)
    with torch.no_grad():
        check("软约束下 δ 逐位不变（不改变部署，所以评估不用读回）",
              torch.equal(ts0.make_adv(x)[1], ts1.make_adv(x)[1]))
    # ⚠️ 这几步走 eval 模式。训练模式的 Dropout(0.5) 会把未训练网络的 δ 放大近百倍，
    # 惩罚项冲到 1e7，读不出信息；eval 模式确定、数字可读，测的东西一样。
    for t in (ts0, ts1):
        t.optimizer.zero_grad(set_to_none=True)
        t.step(x)
    gs0 = torch.cat([p.grad.flatten() for p in ts0.generator.parameters()
                     if p.grad is not None])
    gs1 = torch.cat([p.grad.flatten() for p in ts1.generator.parameters()
                     if p.grad is not None])
    check("软约束改变了生成器收到的梯度（开关接上了）", not torch.allclose(gs0, gs1))
    check("梯度仍然非零、有限", bool(gs1.abs().sum() > 0 and torch.isfinite(gs1).all()))
    check("超标时惩罚项 > 0", ts1.last_penalty > 0, f"penalty = {ts1.last_penalty:.3f}")
    ts_hard = mk_psnr(TGT_S + 6.0)      # 再严 6 dB → 超出比例更大，惩罚必须更重
    ts_hard.optimizer.zero_grad(set_to_none=True)
    ts_hard.step(x)
    check("超出得越多罚得越重（单调）", ts_hard.last_penalty > ts1.last_penalty,
          f"{ts1.last_penalty:.3f} → {ts_hard.last_penalty:.3f}")
    ts_lax = mk_psnr(10.0)         # 10 dB 的目标松到不可能超标
    ts_lax.optimizer.zero_grad(set_to_none=True)
    ts_lax.step(x)
    check("达标时惩罚项恰好为 0（单边 hinge，不会把 δ 压过头）",
          ts_lax.last_penalty == 0.0)

    print("\n[8] 评估结果可重现")
    check("抽图顺序只由 seed 决定", *dataloader_is_seeded())

    print("\n[9] eval.json 的键必须是 ASCII")
    # 中文键在 Windows 上会被按 GBK 写出，换台机器读就是乱码（m784 那份就废了）
    from evaluation import (PAIRING_LABELS, REVERSIBILITY_LABELS,  # noqa: E402
                            pairings, reversibility)
    pair_keys = list(pairings(torch.zeros(4, 3, 8, 8, dtype=torch.int8)))
    rev_keys = list(reversibility(torch.from_numpy(x_u8),
                                  torch.from_numpy(d_int.astype("int8")), scheme))
    bad = [k for k in pair_keys + rev_keys if not k.isascii()]
    check("A/B/C 与可逆性的键全是 ASCII", not bad, "、".join(bad) or "无中文键")
    check("每个键都有对应的中文显示名",
          set(pair_keys) <= set(PAIRING_LABELS) and set(rev_keys) <= set(REVERSIBILITY_LABELS))

    print("\n[10] 自监督评估线的 kNN")
    from ssl_eval import knn_accuracy, ssl_metrics  # noqa: E402
    torch.manual_seed(0)
    n_img, n_cls, dim = 400, 10, 64
    lab = torch.arange(n_img) % n_cls
    centers = torch.nn.functional.normalize(torch.randn(n_cls, dim), dim=1)
    bank = torch.nn.functional.normalize(centers[lab] + 0.25 * torch.randn(n_img, dim), dim=1)
    rand = torch.nn.functional.normalize(torch.randn(n_img, dim), dim=1)

    a_self = knn_accuracy(bank, lab, bank, n_cls)
    a_rand = knn_accuracy(bank, lab, rand, n_cls)
    check("好特征能被 kNN 分对", a_self > 0.9, f"{a_self * 100:.1f}%")
    check("随机特征掉到随机基线", a_rand < 1.5 / n_cls,
          f"{a_rand * 100:.1f}%（基线 {100 / n_cls:.0f}%）")
    # 不排除自己的话，受保护图永远先匹配到它自己的干净版本 → 恒等于满分
    check("必须排除自己，否则恒为 100%",
          knn_accuracy(bank, lab, bank, n_cls, exclude_self=False) == 1.0)
    check("底库与查询不等长时会报错",
          _raises(lambda: knn_accuracy(bank, lab, bank[:10], n_cls)))

    class _Enc(nn.Module):
        def forward(self, t):
            return t.flatten(1)[:, :dim]

    r = ssl_metrics(_Enc(), nn.Identity(), (torch.rand(32, 3, 32, 32) * 255).to(torch.uint8),
                    {"A": torch.zeros(32, 3, 32, 32, dtype=torch.int8)},
                    torch.arange(32) % 4, torch.device("cpu"), batch_size=8)
    check("端到端返回 clean_acc 与各组指标",
          set(r) == {"clean_acc", "A"} and set(r["A"]) == {"acc", "asr", "asr_cond", "cos"})
    check("零扰动时特征余弦为 1", abs(r["A"]["cos"] - 1.0) < 1e-4, f"{r['A']['cos']:.4f}")
    check("零扰动时条件 ASR 为 0", r["A"]["asr_cond"] == 0.0, f"{r['A']['asr_cond']:.4f}")
    check("asr 与 acc 互补", abs(r["A"]["acc"] + r["A"]["asr"] - 1.0) < 1e-9)

    print("\n[11] InfoNCE 损失")
    from anchor_losses import SVAInfoNCELoss, build_criterion  # noqa: E402
    from losses import SVALoss  # noqa: E402

    class _FakeViT:
        """冒充 ViT，只提供 get_feats_and_attn，避免下载真模型。

        形状按真实的来：特征 (B, 1, N, D)（CLS 已剔除），注意力 (B, heads, N+1, N+1)。
        """

        def get_feats_and_attn(self, t, layer, facet, attn_layer):
            b = t.shape[0]
            feats = t.reshape(b, -1)[:, :n_tok * d_tok].reshape(b, 1, n_tok, d_tok)
            attn = (torch.rand(b, 6, n_tok + 1, n_tok + 1) if attn_layer >= 0 else None)
            return feats, attn

    n_tok, d_tok, bsz = 16, 8, 6
    torch.manual_seed(0)
    crit = SVAInfoNCELoss(_FakeViT(), layer=10, facet="key", attn_layer=-1)
    base = torch.rand(bsz, 3, 32, 32)

    check("build_criterion 认得两种损失",
          isinstance(build_criterion("cosine", _FakeViT(), 10, "key", -1), SVALoss)
          and isinstance(build_criterion("infonce", _FakeViT(), 10, "key", -1),
                         SVAInfoNCELoss))
    check("未知损失名会报错", _raises(lambda: build_criterion("bce", _FakeViT(), 10, "key", -1)))

    # 受保护图 == 干净图 = 攻击完全失败。此时「自己对自己」的相似度必然是全场最高，
    # 损失应该取到最大值 —— 任何扰动都只会把它压低
    same = crit(base, base.clone()).item()
    others = [crit(base, torch.rand_like(base)).item() for _ in range(5)]
    check("没攻击时损失取到最大值", same > max(others),
          f"{same:.4f} > 最大的扰动值 {max(others):.4f}")
    check("特征被推开后损失下降", max(others) < same - 0.5,
          f"{same:.4f} → {sum(others) / len(others):.4f}")
    # log-softmax 的值域：上界 0；下界是「自己 −1、别人 +1」的极端，即 −2/τ − log B
    floor = -2 / crit.temperature - math.log(bsz)
    check("损失落在 log-softmax 的值域内", all(floor <= v <= 0 for v in [same, *others]),
          f"[{floor:.2f}, 0]")

    adv = torch.rand_like(base).requires_grad_(True)
    crit(base, adv).backward()
    check("梯度能传到受保护图", adv.grad is not None and adv.grad.abs().sum() > 0,
          f"梯度总量 {adv.grad.abs().sum():.4f}")

    # 注意力加权那条支路也要能跑通（形状对不上会在这里炸）
    crit_attn = SVAInfoNCELoss(_FakeViT(), layer=10, facet="key", attn_layer=10)
    check("带注意力加权时形状对得上", isinstance(crit_attn(base, base.clone()).item(), float))

    print("\n[R] 第四章真实恢复链路：PNG 读回 → 只从保护图重生成 δ → 恢复")
    # 恢复端拿不到原图和原扰动；换批大小、走一遍 8 位 PNG 都不能让 δ 翻 1。
    # 图里故意放大片 0/255，保证有截断，才能核验「误差位置 == 截断位置」
    import tempfile

    from evaluation import derangement
    from protocol import fp32_mode
    from recovery import anchor_recovery, deltas_from_u8

    fp32_mode()
    rs = AnchorScheme(key=bytes.fromhex("42" * 32), size=224, patch=4)
    # 未训练的网络 δ 只有 1e-3 量级，取整后全是 0；调低 tanh 温度让 δ 顶满 ±ε
    rg = AnchorGenerator(eps=16 / 255, patch=4, tanh_temp=1e-3).eval()
    xr_u8 = torch.randint(0, 256, (6, 3, 224, 224), dtype=torch.uint8)
    xr_u8[:, :, :60] = 255
    xr_u8[:, :, 60:120] = 0
    cpu = torch.device("cpu")
    d_a = deltas_from_u8(rg, rs, xr_u8, cpu, batch_size=4)
    d_b = deltas_from_u8(rg, rs, xr_u8, cpu, batch_size=1)
    check("换批大小 δ 逐值相同", torch.equal(d_a, d_b))
    with tempfile.TemporaryDirectory() as tmp:
        rec, rec_img, _ = anchor_recovery(rg, rs, xr_u8, d_a, cpu, Path(tmp) / "png", batch_size=5)
    check("PNG 往返无损", rec["png_lossless"])
    check("重生成的 δ 与原 δ 一致", rec["delta_mismatch"] == 0, f"{rec['delta_mismatch']} 处不同")
    check("误差位置 == 截断位置", rec["error_positions_equal_clip_positions"] and rec["clip_ratio"] > 0,
          f"截断 {rec['clip_ratio'] * 100:.2f}%，截断外误差 {rec['error_outside_clip']}")
    check("C 组置换没有不动点",
          all(bool((derangement(n, s) != torch.arange(n)).all()) for n in (2, 7, 1000) for s in range(5)))

    failed = [n for n, ok in checks if not ok]
    print(f"\n{'=' * 60}")
    if failed:
        print(f"❌ {len(failed)}/{len(checks)} 项失败：" + "、".join(failed))
        return 1
    print(f"✅ {len(checks)} 项全部通过 —— 可以上传到训练机")
    return 0


if __name__ == "__main__":
    sys.exit(main())
