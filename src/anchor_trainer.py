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

from metrics import delta_stats, overflow_rate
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
    """

    def __init__(
        self,
        generator: nn.Module,
        scheme,
        criterion: nn.Module,
        normalize: Callable[[torch.Tensor], torch.Tensor],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> None:
        self.generator = generator
        self.scheme = scheme
        self.criterion = criterion
        self.normalize = normalize
        self.optimizer = optimizer
        self.device = device

        # 坐标和掩码搬到设备上，只做一次
        self.index = scheme.torch_indices(device)
        self.mask = scheme.torch_mask(device)

    def forward(self, img: torch.Tensor):
        """一次前向，返回 (损失, δ)。δ 已经乘过掩码。"""
        z = self.scheme.seed(img, index=self.index)
        delta = self.generator(z) * self.mask
        adv = torch.clamp(img + delta, 0.0, 1.0)
        loss = self.criterion(self.normalize(img), self.normalize(adv))
        return loss, delta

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
        """
        was_training = self.generator.training
        self.generator.eval()
        loss, delta = self.forward(img)
        self.generator.train(was_training)
        return loss.item(), delta

    def save(self, path: str, step: int) -> None:
        torch.save({
            "step": step,
            "generator": self.generator.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)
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

        data = cycle(loader)
        for step in range(start_step, max_steps):
            img, _ = next(data)
            img = img.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            loss, delta = self.forward(img)
            loss.backward()
            self.optimizer.step()
            running += loss.item()

            if (step + 1) % log_every == 0 or step + 1 == max_steps:
                n = log_every if (step + 1) % log_every == 0 else (step + 1 - start_step) % log_every
                eval_loss, eval_delta = self.eval_probe(img)
                rec = {
                    "step": step + 1,
                    "loss": running / max(n, 1),
                    "loss_eval_mode": eval_loss,
                    # 以下全部基于 eval 模式的 δ —— 训练模式的 dropout 会污染跨图统计
                    "overflow": overflow_rate(img, eval_delta),
                    **delta_stats(eval_delta),
                    # 训练模式的值只留作参考，两者的差距 ≈ dropout 制造的假差异
                    "per_image_ratio_train": delta_stats(delta)["per_image_ratio"],
                    "sec_per_step": (time.time() - t0) / max(n, 1),
                }
                if torch.cuda.is_available():
                    rec["vram_gb"] = torch.cuda.max_memory_allocated() / 2**30

                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                log.info(
                    f"step {step + 1}/{max_steps}  loss {rec['loss']:.4f}"
                    f"  (eval {rec['loss_eval_mode']:.4f})"
                    f"  逐图占比 {rec['per_image_ratio']:.4f}"
                    f"  (train模式 {rec['per_image_ratio_train']:.4f})"
                    f"  溢出 {rec['overflow'] * 100:.2f}%"
                    f"  {rec['sec_per_step']:.3f}s/步"
                )
                running, t0 = 0.0, time.time()

            if (step + 1) % ckpt_every == 0 or step + 1 == max_steps:
                self.save(os.path.join(run_dir, "last.pth"), step + 1)
            # last.pth 会被反复覆盖，只能用来续训。想事后评估某个中间步数，
            # 得靠 keep_every 留下不被覆盖的副本（每个约 94 MB）。
            if keep_every and (step + 1) % keep_every == 0:
                self.save(os.path.join(run_dir, f"step_{step + 1:06d}.pth"), step + 1)

        log.info(f"训练结束，日志在 {metrics_path}")
