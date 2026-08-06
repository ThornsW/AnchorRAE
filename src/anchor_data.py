"""数据加载。

上游 `dataloader.py` 写死了 `torchvision.datasets.ImageNet`（需要 devkit 文件），
ImageNet-100 这类按类别分文件夹的数据集用不了，所以另起一份走 ImageFolder。
上游那份保持原样不动。

预处理沿用 dSVA 的 `Resize(256) → CenterCrop(224) → ToTensor`，全程确定性。
`augment=True` 会换成随机裁剪 + 翻转 —— 只在小数据集上需要（同一张图会被反复
看到几十上百遍），ImageNet-100 规模下默认关闭，见 AGENTS.md。
"""

import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from dsva_utils import get_logger

log = get_logger(__name__)

# dSVA 的归一化，与 transforms.py 保持一致
NORMALIZE = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def build_transform(size: int = 224, augment: bool = False) -> T.Compose:
    """注意：这里不做归一化。归一化在训练循环里对 x 和 x_adv 分别施加，
    因为扰动是加在 [0,1] 尺度的原图上的。"""
    if augment:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0),
                                interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ])
    return T.Compose([
        T.Resize(size * 8 // 7, interpolation=T.InterpolationMode.BICUBIC),  # 224 → 256
        T.CenterCrop(size),
        T.ToTensor(),
    ])


def create_dataloader(
    root: str,
    size: int = 224,
    augment: bool = False,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 8,
    pin_memory: bool = True,
    drop_last: bool = True,
    seed: int | None = None,
) -> DataLoader:
    """按 ImageFolder 结构读数据：root/<类名>/*.JPEG

    drop_last 默认开 —— δ 的跨图统计和 BatchNorm 都不喜欢忽大忽小的批次。

    Args:
        seed: 打乱顺序的随机种子。**评估必须传**：评估只取前 N 张图，不定种子的话
            每次抽到的是不同的 N 张，两次结果会差约 0.5 个百分点。训练不用传 ——
            `setup_run` 已经设过全局种子，而且中途改了会让新旧 run 的数据顺序对不上。
    """
    dataset = ImageFolder(root=root, transform=build_transform(size, augment))
    log.info(f"{root} 下找到 {len(dataset)} 张图，{len(dataset.classes)} 类"
             f"{'（已开启随机增强）' if augment else ''}")

    generator = None
    if shuffle and seed is not None:
        import torch

        generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        generator=generator,
    )
