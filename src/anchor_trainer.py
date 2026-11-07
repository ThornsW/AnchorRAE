"""AnchorRAE 的训练循环。

与上游 `trainer.py` 的区别（上游那份保持原样不动）：

1. 生成器吃的是**锚点种子**，不是干净图 —— `z = scheme.seed(x)`
2. 生成器直接吐 δ（`ε·tanh`），不需要 `clamp(G(x) − x, ±ε)` 那一步
3. δ 要乘掩码，锚点位置清零。**不乘的话生成器会学着依赖那 196 个位置的扰动，
   而部署时它们会被清零，攻击强度对不上**
4. 按 `max_steps` 计数而不是 epoch —— 换数据集时步数不变，横向可比
5. 定期存 checkpoint，支持续训
6. 每次记日志都算一遍 δ 跨图统计和溢出率，写进 metrics.jsonl 方便画曲线
"""

import json
import os
import time
from typing import Callable

import torch
import torch.nn as nn

from metrics import adv_psnr, delta_stats, overflow_rate
from dsva_utils import get_logger

log = get_logger(__name__)


def cycle(loader):
    """无限循环数据集 —— max_steps 通常跨越多个 epoch。"""
    while True:
        yield from loader


class AnchorTrainer:
    """
    Args:
        generator: AnchorGenerator，输入种子输出 δ。
        scheme: AnchorScheme，提供锚点坐标和掩码。
        criterion: 特征空间损失，签名是 (归一化的干净图, 归一化的对抗图) -> 标量。
        normalize: 送进代理模型前的归一化。
        optimizer: 优化器。
        device: 设备。
        diversity: 可选的 `InputDiversity`，训练时给损失路径加随机变换（DI）。

            **只作用于损失，不参与扰动的生成与使用** —— δ、受保护图、恢复流程
            全都看不到这个变换，所以可逆性完全不受影响，评估脚本也不需要读它。
            见 `src/diverse_input.py` 的模块文档。

            `None` 或 `mode="none"` 时是彻底的空操作，与改动前逐位等价。
        psnr_target: 受保护图的目标 PSNR（dB），**0 = 关闭（默认），与改动前逐位等价**。
            大于 0 时在损失里加一项 `λ·[max(0, MSE/MSE_target − 1)]²`：达标不罚，
            超标才罚，罚的是超出比例的平方。

            **这是「软」的那一版**，对应 `--psnr-mode soft`。硬的那一版在
            `AnchorGenerator.rms_cap` 里，直接把超标的 δ 缩回去。

            ⚠️ **两者的部署影响完全不同**：软约束只改变权重往哪儿收敛，δ 的生成
            方式一个字没动，所以**评估脚本不需要读这个参数**（跟 `--input-diversity`
            一样）；硬约束会改变 δ，必须读回。
        psnr_lambda: 上面那个 λ。惩罚项起步约 0.5，与 `L_adv`（0.5~0.8）同量级，
            所以 1.0 是合理起点。
    """

    def __init__(
        self,
        generator: nn.Module,
        scheme,
        criteria,
        normalize: Callable[[torch.Tensor], torch.Tensor],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        diversity=None,
        psnr_target: float = 0.0,
        psnr_lambda: float = 1.0,
    ) -> None:
        self.generator = generator
        self.scheme = scheme
        # 统一成 [(权重, 损失), ...]。单路就是一个元素，双路两个
        self.criteria = ([(1.0, criteria)] if isinstance(criteria, nn.Module)
                         else list(criteria))
        self.normalize = normalize
        self.optimizer = optimizer
        self.device = device
        self.diversity = diversity if (diversity and diversity.enabled) else None
        # 软 PSNR 约束：PSNR = -10·log10(MSE) → 目标 MSE = 10^(-P/10)。
        # 0 = 关闭，与改动前逐位等价。
        self.mse_target = 10.0 ** (-psnr_target / 10.0) if psnr_target > 0 else 0.0
        self.psnr_lambda = psnr_lambda
        self.last_penalty = 0.0

        # 坐标和掩码搬到设备上，只做一次
        self.index = scheme.torch_indices(device)
        self.mask = scheme.torch_mask(device)

    def make_adv(self, img: torch.Tensor):
        """种子 → δ → 对抗图。返回 (对抗图, δ)。

        `input_mode="image"` 时生成器直接吃干净图（dSVA 的做法）—— 那是不可逆的
        诊断配置，只用来量「为了可逆牺牲了多少攻击强度」。
        """
        if getattr(self.generator, "input_mode", "seed") == "image":
            z = img
        else:
            z = self.scheme.seed(img, index=self.index)
        delta = self.generator(z) * self.mask
        return torch.clamp(img + delta, 0.0, 1.0), delta

    def forward(self, img: torch.Tensor):
        """不做反向时用：返回 (加权总损失, δ)。"""
        adv, delta = self.make_adv(img)
        img_n, adv_n = self.normalize(img), self.normalize(adv)
        loss = sum(w * c(img_n, adv_n) for w, c in self.criteria)
        return loss, delta

    def step(self, img: torch.Tensor):
        """一次完整的前向 + 反向，返回 (各路损失值, δ)。

        **不把多路损失合成一张计算图。** 做法是在对抗图处切断：每一路各自反向到
        `adv` 就释放自己那张图，最后用累加的梯度一次性穿过生成器。

        这样显存峰值 = 生成器 + **一份** ViT，而不是生成器 + 两份 ViT。双路时
        大约省 10 GB —— 直接决定 batch 32 能不能在 32 GB 卡上跑完整方法。
        数学上与直接 `sum(losses).backward()` 完全等价。
        """
        adv, delta = self.make_adv(img)
        probe = adv.detach().requires_grad_(True)     # 切断点
        img_n = self.normalize(img)

        # DI：每步抽一次变换参数，**干净图和对抗图共用同一份**。两边不一致的话
        # 特征在空间上就对不齐（SVALoss 还要用干净图的 CLS 注意力加权），损失变噪声。
        # 两路损失也共用同一个视角，保持可比。
        di = self.diversity.sample(img_n.shape[-1]) if self.diversity else None
        view = (lambda t: self.diversity.apply(t, di)) if di else (lambda t: t)

        values = []
        for w, crit in self.criteria:
            loss = crit(view(img_n), view(self.normalize(probe)))
            (w * loss).backward()                     # 只穿这一路的 ViT，然后释放
            values.append(loss.item())

        if self.mse_target:
            # 软约束：只惩罚超标的部分。用 `adv`（已经 clip 过）而不是 δ，
            # 量的才是受保护图的真实误差，与部署口径一致。
            #
            # 这条不经过 ViT，图很轻，所以先 backward 再 retain_graph 让下面那步复用。
            #
            # ⚠️ 口径提醒：这里的 adv 来自**训练模式**，残差块的 Dropout(0.5) 会让 δ
            # 与部署（eval 模式）不完全一致。收敛后两者差距很小（train/eval 损失差
            # 100 步内就降到 0.0015），但**验收要看日志里的 `adv_psnr`** —— 那个数
            # 是 eval 模式算的，才是受保护图的真实 PSNR。
            # 硬约束没有这个问题：缩放在两种模式下都执行。
            mse = (adv - img).pow(2).flatten(1).mean(1)
            pen = torch.clamp(mse / self.mse_target - 1.0, min=0.0).pow(2).mean()
            self.last_penalty = pen.item()
            (self.psnr_lambda * pen).backward(retain_graph=True)

        adv.backward(probe.grad)                      # 累加的梯度一次性穿生成器
        return values, delta

    @torch.no_grad()
    def eval_probe(self, img: torch.Tensor):
        """同一批图在 eval() 模式下跑一遍，返回 (损失, δ)。

        **δ 的跨图统计必须用这里的 δ，不能用训练模式的。** 生成器的 6 个残差块里都有
        `Dropout(0.5)`，训练模式下每个样本的 dropout 掩码相互独立，会凭空制造巨大的
        逐图差异，把 `per_image_ratio` 顶到 0.95 以上 —— 跟生成器有没有真的利用种子
        毫无关系。用它做 Go/No-Go 会直接得到假阳性。

        部署（保护和恢复）也是 eval() 模式，所以这里算出来的才是真正相关的数。

        顺带：eval 损失与训练损失的差就是「训练/部署不一致」的大小。差得多说明
        BatchNorm 统计量没收敛，或者该考虑换 InstanceNorm。

        **这里不施加 DI 变换**（`forward` 走的是原始视角）。理由：这个数要在
        step 之间、run 之间横向比，掺进随机变换就没法比了。开了 DI 之后训练损失
        会系统性地高于这个数 —— 那是变换带来的，不是不一致带来的。
        """
        was_training = self.generator.training
        self.generator.eval()
        loss, delta = self.forward(img)
        self.generator.train(was_training)
        return loss.item(), delta

    def save(self, path: str, step: int) -> None:
        # 先写临时文件再替换：写到一半被中断也不会留下坏的 last.pth，续训不受影响
        tmp = f"{path}.tmp"
        torch.save({
            "step": step,
            "generator": self.generator.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, tmp)
        os.replace(tmp, path)
        log.info(f'已保存 checkpoint -> "{path}"（step {step}）')

    def load(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(ckpt["generator"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        log.info(f'已从 "{path}" 恢复，step {ckpt["step"]}')
        return ckpt["step"]

    def train(
        self,
        loader,
        run_dir: str,
        max_steps: int,
        log_every: int = 100,
        ckpt_every: int = 2000,
        keep_every: int = 0,
        start_step: int = 0,
    ) -> None:
        self.generator.train()
        metrics_path = os.path.join(run_dir, "metrics.jsonl")
        running, t0 = 0.0, time.time()

        n_parts = len(self.criteria)
        running_parts = [0.0] * n_parts
        data = cycle(loader)
        for step in range(start_step, max_steps):
            img, _ = next(data)
            img = img.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            values, delta = self.step(img)
            self.optimizer.step()

            total = sum(w * v for (w, _), v in zip(self.criteria, values))
            running += total
            for i, v in enumerate(values):
                running_parts[i] += v

            if (step + 1) % log_every == 0 or step + 1 == max_steps:
                n = log_every if (step + 1) % log_every == 0 else (step + 1 - start_step) % log_every
                eval_loss, eval_delta = self.eval_probe(img)
                rec = {
                    "step": step + 1,
                    "loss": running / max(n, 1),
                    "loss_eval_mode": eval_loss,
                    # 以下全部基于 eval 模式的 δ —— 训练模式的 dropout 会污染跨图统计
                    "overflow": overflow_rate(img, eval_delta),
                    "adv_psnr": adv_psnr(img, eval_delta),
                    **delta_stats(eval_delta, eps=getattr(self.generator, "eps", None)),
                    # 训练模式的值只留作参考，两者的差距 ≈ dropout 制造的假差异
                    "per_image_ratio_train": delta_stats(delta)["per_image_ratio"],
                    "sec_per_step": (time.time() - t0) / max(n, 1),
                }
                if n_parts > 1:      # 双路时分别记，方便看两路是否失衡
                    rec["loss_parts"] = [p / max(n, 1) for p in running_parts]
                if self.mse_target:  # 软 PSNR 约束：这个数掉到 0 就是已经达标
                    rec["psnr_penalty"] = self.last_penalty
                if torch.cuda.is_available():
                    rec["vram_gb"] = torch.cuda.max_memory_allocated() / 2**30

                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                parts = (f"  [{' '.join(f'{p:.3f}' for p in rec['loss_parts'])}]"
                         if n_parts > 1 else "")
                log.info(
                    f"step {step + 1}/{max_steps}  loss {rec['loss']:.4f}{parts}"
                    f"  (eval {rec['loss_eval_mode']:.4f})"
                    f"  逐图占比 {rec['per_image_ratio']:.4f}"
                    f"  溢出 {rec['overflow'] * 100:.2f}%"
                    f"  PSNR {rec['adv_psnr']:.2f}dB"
                    f"  {rec['sec_per_step']:.3f}s/步"
                )
                running, t0 = 0.0, time.time()
                running_parts = [0.0] * n_parts

            if (step + 1) % ckpt_every == 0 or step + 1 == max_steps:
                self.save(os.path.join(run_dir, "last.pth"), step + 1)
            # last.pth 会被反复覆盖，只能用来续训。想事后评估某个中间步数，
            # 得靠 keep_every 留下不被覆盖的副本（每个约 94 MB）。
            if keep_every and (step + 1) % keep_every == 0:
                self.save(os.path.join(run_dir, f"step_{step + 1:06d}.pth"), step + 1)

        log.info(f"训练结束，日志在 {metrics_path}")
