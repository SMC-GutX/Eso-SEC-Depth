# Patient-level gastroscopy classification

Classify a gastroscopy case as `M` or `SM` using attention-based multiple-instance learning (ABMIL). Each case prediction pools the embeddings of all images in its folder.

## Install

Use Python 3.11.

```sh
python -m pip install -r requirements.txt
```

## GastroNet-5M study inference

The original study model uses a fine-tuned GastroNet-5M ViT-B/14 encoder and an ABMIL head. Inference requires a full model state dictionary containing both components. Licensing restrictions prevent distribution of the fine-tuned weights.

```sh
python infer_gastronet.py /path/to/case --checkpoint YOUR_CHECKPOINT.pth
```

The command writes a JSON prediction and the probabilities for `M` and `SM` to standard output.

## GutCore training

This pipeline trains an ABMIL head on frozen features from the released GutCore ViT-L/14 encoder. Request access on Hugging Face and authenticate to download the encoder. The weights are licensed for noncommercial academic research. [GutCore model card](https://huggingface.co/SMC-GutX/GutCore)

```sh
python -m pip install 'gutcore @ git+https://github.com/SMC-GutX/GutCore.git@139b93a9b32b35324dbb0890ffb938f9d003dff2'
hf auth login
```

Arrange the images directly inside the case folders.

```text
dataset/
├── M/
│   └── case_001/
│       ├── image_01.jpg
│       └── image_02.jpg
└── SM/
    └── case_002/
        └── image_01.jpg
```

Use a unique folder name for each patient. If a patient has multiple exams, put their images in the same folder. Supply both labels and at least four cases. The command splits cases approximately 80/10/10 with seed 0. Both labels are represented in each split when the case counts and split sizes permit it.

```sh
python train_gutcore.py /path/to/dataset --output runs/gutcore
```

Use a fresh output directory for each run. The encoder is downloaded automatically at revision `v0.1.0`. You can also pass `--encoder-weights` with a downloaded `GutCore-ViT-L.pth` file.

Validation cross-entropy drives early stopping and selection of `best_head.pt`. The script reloads that checkpoint and evaluates the test set once. `splits.json` records split membership. `predictions.npz` contains `case_ids`, `y_true`, `y_prob`, and `class_names`. Labels and probability columns use the order `M`, `SM`.

## GutCore inference

To classify a new case, use the frozen GutCore encoder and the trained ABMIL head from `best_head.pt`. If training used `--encoder-weights`, pass the same weights for inference.

```sh
python infer_gutcore.py /path/to/case --checkpoint runs/gutcore/best_head.pt
```

The command reads the images directly inside the case folder and writes a JSON prediction with probabilities for `M` and `SM`.
