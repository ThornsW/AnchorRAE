"""锚点机制：密钥 → 位置 → 种子 / 掩码 / 保护 / 恢复。

这是 AnchorRAE 的核心，也是唯一需要 bit 级确定性的部分。设计要点：

- 密钥只决定一件事：196 个块里每块取哪个像素
- 锚点位置不加扰动 → 受保护图上这些像素与原图逐位相同 → 恢复端能读回同一个种子
- 全部用 numpy + hashlib，不依赖 torch，本地可跑可测

索引与掩码对 numpy 数组和 torch 张量都适用（都支持高级索引）。掩码以 numpy
形式给出，训练代码里 `torch.from_numpy(scheme.mask)` 转一次即可。

⚠️ 派生必须用 hashlib（标准库，行为永久固定）。不要换成 np.random 或
torch.Generator —— 版本或平台差异会让已发布的数据集永久解不开。
"""

import hashlib

import numpy as np


def derive_anchors(key: bytes, grid: int, patch: int) -> np.ndarray:
    """密钥 → 每块内的偏移 → 图上绝对坐标。

    每块取 2 字节组成 16 位整数再对 patch² 取模。patch 是 2 的幂时 65536 能被
    patch² 整除，取模无偏。

    Args:
        key: 密钥字节串，建议 32 字节。
        grid: 每边的块数（224 / 16 = 14）。
        patch: 块边长。

    Returns:
        形状 (grid*grid, 2) 的坐标，列依次为 (y, x)，按块的行主序排列。
    """
    n = grid * grid
    stream = hashlib.shake_256(key + b"anchor-positions").digest(n * 2)
    raw = np.frombuffer(stream, dtype=">u2").astype(np.int64)
    dy, dx = np.divmod(raw % (patch * patch), patch)
    by, bx = np.divmod(np.arange(n), grid)
    return np.stack([by * patch + dy, bx * patch + dx], axis=1)


class AnchorScheme:
    """由一个密钥确定的一套锚点方案。

    Args:
        key: 密钥字节串。
        size: 图像边长，必须能被 patch 整除。
        patch: 分块边长，默认 16 → 14×14 = 196 个锚点。
    """

    def __init__(self, key: bytes, size: int = 224, patch: int = 16) -> None:
        if size % patch:
            raise ValueError(f"size {size} 不能被 patch {patch} 整除")
        self.size, self.patch = size, patch
        self.grid = size // patch
        self.coords = derive_anchors(key, self.grid, patch)

        # 1 = 可以加扰动，0 = 锚点，必须保持原值
        mask = np.ones((1, 1, size, size), dtype=np.float32)
        mask[0, 0, self.coords[:, 0], self.coords[:, 1]] = 0.0
        self.mask = mask

    @property
    def m(self) -> int:
        """锚点个数。"""
        return len(self.coords)

    def seed(self, x, index=None):
        """从图像读出种子。

        Args:
            x: (B, 3, H, W)，numpy 数组或 torch 张量，取值 [0,1]。
            index: 可选的 (ys, xs)，来自 `torch_indices()`。在 GPU 上训练时传进来，
                免得每步都把 numpy 坐标搬到显卡上。

        Returns:
            (B, 3, grid, grid)，与输入同类型。因为坐标按块行主序排列，
            reshape 后的空间位置与原图的块位置一一对应。
        """
        ys, xs = index if index is not None else (self.coords[:, 0], self.coords[:, 1])
        z = x[:, :, ys, xs]
        return z.reshape(x.shape[0], 3, self.grid, self.grid)

    def coord_channels(self, mode: str):
        """坐标条件通道（CoordConv 那一路）。密钥一定，结果就定 —— 恢复端能重算出
        逐位相同的张量，所以**不增加边信道，也不影响可逆性**。

        ## 为什么需要它

        密钥在每个 patch×patch 块里挑一个像素当锚点，每块挑的位置不同。生成器拿到
        的只是一张马赛克缩略图，**不知道每个值采样自块内哪个位置** —— 同一个亮度出现
        在块的左上角还是右下角，对应完全不同的局部结构。

        这个偏移图是固定的（密钥定死），理论上网络可以背下来。但**卷积结构上做不到**：
        同一套滤波器扫过整张图，在每个位置做相同的运算，无法表达「这一块是这样、
        那一块是那样」的位置相关信息。这正是 CoordConv（Liu et al., NeurIPS 2018）
        指出的盲区 —— 解法是别让网络去记，直接把坐标当输入通道喂进去。

        Args:
            mode: `none` / `offset`（只给块内偏移）/ `full`（再加绝对位置）。

                ⚠️ **`full` 有反向风险。** 绝对位置让生成器更容易画出「第几行第几列
                固定长这样」的图案，而这种与图像内容无关的成分定义上就是**通用扰动** ——
                实测攻击力接近零（B 组 1.4~2.5%），且频谱诊断发现现有通用成分的 65%
                是一张没用的网格。输入多样性实验也显示扰动越逐图指标越好。
                **先只用 `offset`。**

        Returns:
            `(offset, grid)`，未启用的那个为 None。

            - `offset` (1, 2, grid, grid)：每块的锚点在块内的偏移，归一化到 [-1, 1]。
              **与种子同分辨率**，要跟种子一起放大。
            - `grid` (1, 2, size, size)：每个像素的绝对位置，归一化到 [-1, 1]。
              **是全分辨率的**，要在放大之后才拼接。
        """
        import torch

        if mode not in ("none", "offset", "full"):
            raise ValueError(f"coord 只能是 none/offset/full，收到 {mode!r}")
        if mode == "none":
            return None, None

        # 块内偏移：坐标减去所属块的左上角
        by, bx = np.divmod(np.arange(self.m), self.grid)
        dy = self.coords[:, 0] - by * self.patch
        dx = self.coords[:, 1] - bx * self.patch
        span = max(self.patch - 1, 1)          # patch=1 时没有块内自由度
        off = np.stack([dy, dx]).reshape(2, self.grid, self.grid).astype(np.float32)
        off = off / span * 2.0 - 1.0 if self.patch > 1 else np.zeros_like(off)
        offset = torch.from_numpy(off)[None]

        if mode == "offset":
            return offset, None

        lin = np.linspace(-1.0, 1.0, self.size, dtype=np.float32)
        gy, gx = np.meshgrid(lin, lin, indexing="ij")
        return offset, torch.from_numpy(np.stack([gy, gx]))[None]

    def torch_indices(self, device=None):
        """锚点坐标的 torch 版本，配合 `seed(x, index=...)` 用。惰性导入 torch，
        这样本模块在没有 torch 的环境里照样能用。"""
        import torch

        return (
            torch.as_tensor(self.coords[:, 0], device=device),
            torch.as_tensor(self.coords[:, 1], device=device),
        )

    def torch_mask(self, device=None):
        """掩码的 torch 版本，(1, 1, H, W)，锚点处为 0。"""
        import torch

        return torch.from_numpy(self.mask).to(device)


def quantize(delta: np.ndarray, eps_int: int) -> np.ndarray:
    """浮点扰动 → 整数扰动。

    生成器输出的 δ 在 [0,1] 尺度上，乘 255 取整落到像素格上。不量化的话
    `round(x + δ) − δ ≠ x`，恢复必然有误差。

    Args:
        delta: (B, 3, H, W)，[0,1] 尺度。
        eps_int: 8 位尺度上的扰动上界，例如 10。

    Returns:
        整数扰动，取值在 [-eps_int, eps_int]。
    """
    return np.clip(np.rint(delta * 255.0), -eps_int, eps_int)


def protect(x_u8: np.ndarray, delta_int: np.ndarray, mask: np.ndarray):
    """加扰动生成受保护图。

    Args:
        x_u8: (B, 3, H, W) uint8 原图。
        delta_int: 整数扰动，来自 `quantize`。
        mask: `AnchorScheme.mask`，锚点处为 0。

    Returns:
        (受保护图 uint8, 溢出像素个数)。溢出是指 x + δ 落到 [0,255] 之外被
        截断的像素 —— 这些位置恢复不回去，个数决定「无损」还是「近无损」。
    """
    raw = x_u8.astype(np.int32) + (delta_int * mask).astype(np.int32)
    overflow = int(((raw < 0) | (raw > 255)).sum())
    return np.clip(raw, 0, 255).astype(np.uint8), overflow


def recover(xp_u8: np.ndarray, delta_int: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """减掉扰动还原原图。δ 必须与保护时逐位相同。"""
    raw = xp_u8.astype(np.int32) - (delta_int * mask).astype(np.int32)
    return np.clip(raw, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    scheme = AnchorScheme(key=bytes.fromhex("42" * 32))
    eps_int = 10

    print(f"锚点数 m = {scheme.m}，占全图 {scheme.m / scheme.size**2 * 100:.2f}%")
    print(f"掩码里 0 的个数 = {int((scheme.mask == 0).sum())}（应等于 m）")

    # 拿真实图片测，退化到随机图也能跑
    try:
        from pathlib import Path

        from PIL import Image

        root = Path("data/caltech256/256_ObjectCategories")
        files = sorted(root.rglob("*.jpg"))[:64]
        x = np.stack([
            np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC))
            for p in files
        ]).transpose(0, 3, 1, 2)
        print(f"用 {len(x)} 张 Caltech-256 真实图片")
    except Exception as e:
        x = rng.integers(0, 256, (64, 3, 224, 224), dtype=np.uint8)
        print(f"用随机图（{e}）")

    # 用随机 δ 冒充生成器输出，只验证锚点机制本身
    delta = rng.uniform(-eps_int / 255, eps_int / 255, x.shape).astype(np.float32)
    delta_int = quantize(delta, eps_int)

    xp, overflow = protect(x, delta_int, scheme.mask)
    xr = recover(xp, delta_int, scheme.mask)

    ys, xs = scheme.coords[:, 0], scheme.coords[:, 1]
    anchors_intact = np.array_equal(x[:, :, ys, xs], xp[:, :, ys, xs])
    seed_match = np.array_equal(
        scheme.seed(x.astype(np.float32) / 255),
        scheme.seed(xp.astype(np.float32) / 255),
    )

    total = x.size
    wrong = int((xr != x).sum())
    mse = float(((xr.astype(np.float64) - x) ** 2).mean())

    print(f"\n① 锚点像素在受保护图上原封不动 : {'✅' if anchors_intact else '❌'}")
    print(f"② 从 x 和从 x_p 读出的种子一致  : {'✅' if seed_match else '❌'}")
    print(f"③ 溢出像素                      : {overflow}/{total} ({overflow/total*100:.2f}%)")
    print(f"④ 恢复错误的像素                : {wrong}/{total} ({wrong/total*100:.2f}%)")
    print(f"   恢复 PSNR                    : "
          f"{'∞ (bit-exact)' if mse == 0 else f'{10 * np.log10(255**2 / mse):.2f} dB'}")
    print(f"   错误像素数 == 溢出像素数     : {'✅' if wrong == overflow else '❌'}")
