# AnchorRAE

AnchorRAE: Reversible Adversarial Examples via Key-Selected Anchor Pixels

<img src="assets/overview.png" alt="AnchorRAE overview" width="100%" />

## TL;DR

AnchorRAE protects unlabeled image datasets with reversible adversarial perturbations. A
32-byte secret key selects one <ins>anchor pixel</ins> per spatial block. The anchors stay
unperturbed and seed a public generator, trained with <ins>dual DINO and MAE ViT features</ins>,
so every image gets its own perturbation. An authorized receiver reads the anchors from the
protected image, regenerates the perturbation and subtracts it, with no side information and
no inverse network.

## Setup

Python ≥ 3.11.

```bash
pip install torch torchvision timm numpy pillow scipy rich "jsonargparse[signatures]" scikit-image matplotlib pyarrow huggingface-hub
python scripts/smoke_test.py          # synthetic data, CPU
```

## Data

```bash
python scripts/prepare_imagenet100.py --out data/imagenet100
python scripts/ch4/prepare_caltech256.py
```

Evaluation images are listed in `config/ch4/`.

## Training

```bash
python scripts/train.py --data data/imagenet100/train --patch 4 \
    --model dino_vitb16 mae_vitb16 --max-steps 10000 --eps 10 \
    --run-name anchorrae-in100-eps10 --save-dir outputs/runs
```

`--patch 4` gives 3,136 anchors on a 224×224 image. All experiment configurations are in
`scripts/ch4/jobs.py`; `scripts/ch4/run.py` trains and evaluates them in order.

## Evaluation

```bash
python scripts/ch4/evaluate.py --checkpoint outputs/runs/anchorrae-in100-eps10/last.pth \
    --manifest config/ch4/imagenet100_eval.txt
```

Attack success is measured with kNN on four self-supervised ResNet-50 encoders (DINO, SwAV,
Barlow Twins, VICReg) that are not used in training. Recovery is checked end to end: protected
images are saved as PNG, read back, and the perturbation is regenerated from the anchors.

## Protect and recover an image

Protect one image, save it as PNG, read it back and recover it:

```bash
python scripts/demo_protect_recover.py --checkpoint outputs/runs/anchorrae-in100-eps10/last.pth \
    --image photo.jpg
```

The key and generator settings are read from the `env.json` saved with the checkpoint.
`train.py --key` sets the 32-byte secret key in hex; the default is a fixed example key, so
use your own in practice.

Values clipped to [0, 255] during protection cannot be restored; all others are restored
exactly. Exact recovery requires protector and receiver to compute the perturbation the same
way: same kind of device, fp32, one image at a time.

## Acknowledgements

The generator, ViT feature extraction and trainer build on
[dSVA](https://github.com/spencerwooo/dSVA) (MIT). We thank the authors of
[SRAE](https://github.com/zjwei-nuist/SRAE), whose official code we used for the SRAE
baseline; that code is not included here. See `THIRD_PARTY_NOTICES.md`.

## License

The source code is released under the [MIT License](LICENSE). Files taken from dSVA keep
their own MIT license; see `THIRD_PARTY_NOTICES.md`.
