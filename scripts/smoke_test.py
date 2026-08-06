"""上传到训练机之前的本地冒烟测试。

不需要 GPU，不需要联网，几秒钟跑完。用假损失替代 DINO/MAE，所以不会触发
torch.hub 下载 —— 验证的是我们自己写的部分：锚点方案、生成器、掩码、指标、训练循环。

    python scripts/smoke_test.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anchor import AnchorScheme, protect, quantize, recover  # noqa: E402
from anchor_generator import AnchorGenerator  # noqa: E402
from anchor_trainer import AnchorTrainer  # noqa: E402
from metrics import delta_stats, overflow_rate, recovery_psnr_bound  # noqa: E402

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

    failed = [n for n, ok in checks if not ok]
    print(f"\n{'=' * 60}")
    if failed:
        print(f"❌ {len(failed)}/{len(checks)} 项失败：" + "、".join(failed))
        return 1
    print(f"✅ {len(checks)} 项全部通过 —— 可以上传到训练机")
    return 0


if __name__ == "__main__":
    sys.exit(main())
