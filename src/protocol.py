"""第四章评估协议的公共部分：样本清单、读回训练配置、fp32 模式。

## 样本清单

所有正式评估都按 `config/ch4/*.txt` 里的清单取图，顺序固定，ASR 与像素指标用同一份。
清单格式：

    # root: data/imagenet100/validation
    000_spiny_lobster/000123.jpg<TAB>0
    ...

`root` 是相对仓库根目录的数据路径，换机器时用 `--data-root` 覆盖即可，清单本身不变。
清单文件的 sha256 写进每份评估结果，汇总时据此判断是否同一批图。

ImageNet-100 的清单复现历史评估的选图：旧 `evaluate_ssl.py` 用
`DataLoader(shuffle=True, generator=manual_seed(0))` 取前 10,000 张。DataLoader 建迭代器时
会先从同一个 generator 抽一个 base seed，再由 `RandomSampler` 做 `randperm`，所以这里
直接用同样的 DataLoader 机制生成顺序，不手写 `randperm`。
"""

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader

from anchor import AnchorScheme
from anchor_data import build_transform
from anchor_generator import AnchorGenerator, rms_cap_from

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = ROOT / "config" / "ch4"


def fp32_mode() -> None:
    """保护与恢复必须锁 fp32。

    PyTorch 默认让 cuDNN 卷积走 TF32（`torch.backends.cudnn.allow_tf32 = True`），
    δ 会在取整边界附近翻 1，恢复端算不回同一个整数扰动。训练可以开 TF32，评估不行。
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- 样本清单

def write_manifest(path: Path, root: str, entries: list[tuple[str, int]]) -> str:
    """写清单并返回 sha256。entries 是 (相对 root 的路径, 标签)。

    按字节写：`write_text` 在 Windows 上会把 `\\n` 换成 `\\r\\n`，sha256 就和 Linux 上的不同了。
    """
    lines = [f"# root: {root}"] + [f"{p}\t{y}" for p, y in entries]
    data = ("\n".join(lines) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_manifest(path: Path) -> tuple[str, list[tuple[str, int]], str]:
    """返回 (root, entries, sha256)。"""
    raw = Path(path).read_bytes()
    root, entries = "", []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("# root:"):
            root = line.split(":", 1)[1].strip()
        elif line and not line.startswith("#"):
            p, y = line.split("\t")
            entries.append((p, int(y)))
    return root, entries, hashlib.sha256(raw).hexdigest()


class _Index(Dataset):
    def __init__(self, n: int):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def legacy_eval_order(n: int, seed: int = 0, batch_size: int = 64) -> list[int]:
    """历史评估的抽样顺序：与 `create_dataloader(shuffle=True, seed=seed)` 完全一致。"""
    loader = DataLoader(_Index(n), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    return torch.cat(list(loader)).tolist()


def imagefolder_entries(root: Path) -> list[tuple[str, int]]:
    """ImageFolder 的样本顺序（类名排序、类内文件名排序），路径相对 root，一律用 `/` 分隔。"""
    ds = ImageFolder(str(root))
    return [(Path(p).relative_to(root).as_posix(), y) for p, y in ds.samples]


class ManifestDataset(Dataset):
    """按清单读图。预处理与训练、历史评估相同：Resize(256, bicubic) → CenterCrop(224)。"""

    def __init__(self, root: Path, entries: list[tuple[str, int]], size: int = 224):
        self.root = Path(root)
        self.entries = entries
        self.transform = build_transform(size, augment=False)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        p, y = self.entries[i]
        return self.transform(default_loader(str(self.root / p))), y


def manifest_loader(manifest: Path, data_root: str | None = None, batch_size: int = 64,
                    num_workers: int = 8, size: int = 224):
    """按清单顺序出图的 DataLoader（不打乱）。返回 (loader, 清单信息)。"""
    root, entries, sha = read_manifest(manifest)
    root_path = Path(data_root) if data_root else ROOT / root
    ds = ManifestDataset(root_path, entries, size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(), drop_last=False)
    info = {"manifest": Path(manifest).name, "manifest_sha256": sha,
            "data_root": str(root_path), "num_images": len(entries)}
    return loader, info


# ---------------------------------------------------------------- 训练配置读回

def resolve_config(checkpoint: Path) -> dict:
    """锚点与生成器参数一律从训练时的 env.json 读，手动指定容易把种子搞错。"""
    env = Path(checkpoint).parent / "env.json"
    cfg = json.loads(env.read_text(encoding="utf-8")) if env.exists() else {}
    if not cfg:
        print(f"⚠ 没找到 {env}，用默认值 —— 请自行确认与训练时一致")
    return {
        "key": cfg.get("key", "42" * 32),
        "patch": cfg.get("patch", 16),
        "size": cfg.get("size", 224),
        "eps": cfg.get("eps", 10),
        "tanh_temp": cfg.get("tanh_temp", 1.0),
        "gen_input": cfg.get("gen_input", "seed"),
        "upsample": cfg.get("upsample", "nearest"),
        "coord": cfg.get("coord", "none"),
        "global_branch": cfg.get("global_branch", False),
        # 只有 hard 模式会改变 δ，soft 模式不用读回
        "rms_cap": rms_cap_from(cfg),
    }


def load_run(checkpoint: Path, device) -> tuple[AnchorGenerator, AnchorScheme, dict, int]:
    """按 env.json 重建生成器并载入权重，返回 (eval 模式的生成器, 锚点方案, 配置, 步数)。"""
    cfg = resolve_config(checkpoint)
    scheme = AnchorScheme(key=bytes.fromhex(cfg["key"]), size=cfg["size"], patch=cfg["patch"])
    generator = AnchorGenerator(eps=cfg["eps"] / 255.0, patch=cfg["patch"],
                                tanh_temp=cfg["tanh_temp"],
                                input_mode=cfg["gen_input"],
                                upsample=cfg["upsample"],
                                coord=cfg["coord"], coord_source=scheme,
                                global_branch=cfg["global_branch"],
                                rms_cap=cfg["rms_cap"], mask_source=scheme).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    generator.load_state_dict(ckpt["generator"])
    generator.eval()
    return generator, scheme, cfg, int(ckpt.get("step", -1))
