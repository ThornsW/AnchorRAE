# Third-Party Notices

## dSVA

These files come from the official dSVA implementation:

- `src/model.py`, `src/generator.py`, `src/losses.py`, `src/trainer.py`,
  `src/dataloader.py`, `src/transforms.py`
- `src/dsva_utils.py` (upstream `utils.py`)
- `config/dino_vitb16_default.yaml`, `config/mae_vitb16_default.yaml`

Source: https://github.com/spencerwooo/dSVA, branch `dev`, commit
`6348bb3f968011f2eaeb6d695ac2f73a797a0d60` (2025-11-04).

Paper: Shangbo Wu, Yu-an Tan, Ruinan Ma, Wencong Ma, Dehua Zhu, Yuanzhang Li.
*Boosting Generative Adversarial Transferability with Self-supervised Vision
Transformer Features.* ICCV 2025. arXiv:2506.21046.

Changes from upstream:

1. Imports use `from X import Y` instead of `from dsva.X import Y` (flat `src/` layout).
2. `utils.py` is renamed `dsva_utils.py`. DINO's `torch.hub` code runs
   `from utils import trunc_normal_`; a module already cached under the name `utils`
   makes that import fail.
3. `dsva_utils.py` opens its log and `env.json` files with `encoding="utf-8"`.

### MIT License

```
MIT License

Copyright (c) 2025 Shangbo Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## SRAE (not included)

The Section IV-B baseline was reproduced from the official SRAE code,
https://github.com/zjwei-nuist/SRAE (Jiawei Zhang, Jinwei Wang, Hao Wang, Xiangyang Luo,
IEEE TCSVT 2022, doi:10.1109/TCSVT.2022.3207008). The upstream code has no license, so
neither our adapted copy nor the trained SRAE weights are distributed. `scripts/ch4/run.py`
skips SRAE jobs and `scripts/ch4/evaluate.py --method srae` stops with a message when the
code is absent. Our adaptation kept the SRAE network definitions and training step, wrote
per-epoch metrics, made training resumable, and added 8-bit protect/recover functions and
an ImageNet-100 white-box target.

## Models and data used at run time (not redistributed)

| Use | Source |
|---|---|
| Surrogate DINO ViT-B/16 | `torch.hub` `facebookresearch/dino:main` |
| Surrogate MAE ViT-B/16 | `timm` `timm/vit_base_patch16_224.mae` |
| Target encoders (evaluation only) | `torch.hub` `facebookresearch/dino:main` (`dino_resnet50`), `facebookresearch/swav:main`, `facebookresearch/barlowtwins:main`, `facebookresearch/vicreg:main` (all `resnet50`) |
| ImageNet-100 | Hugging Face `ilee0022/ImageNet100` (ImageNet terms of use) |
| Caltech-256 | Caltech Data, `256_ObjectCategories` |

These are downloaded by the scripts and remain under their own licenses and terms.
`config/ch4/` contains only file names and labels of the images used.
