# Dataset Preparation Guide

This project operates on paired **H&E** (input domain `A`) and **HER2 IHC** (target domain `B`) breast histopathology image patches, such as the public Breast Cancer Immunohistochemical (BCI) benchmark dataset.

## 1. Expected Directory Layout

Place your raw H&E and IHC patches into separate domain folders with identical filenames and splits:

```text
data/
├── A/                     # H&E stained input patches
│   ├── train/
│   │   ├── 00000_train_1+.png
│   │   └── ...
│   └── test/
│       ├── 00001_test_3+.png
│       └── ...
└── B/                     # Corresponding IHC (HER2) target patches
    ├── train/
    │   ├── 00000_train_1+.png
    │   └── ...
    └── test/
        ├── 00001_test_3+.png
        └── ...
```

### Filename Convention for HER2 Grade Supervision

When training with `her2` enabled in `--pattern` (for example, `L1_ssim_ASP_her2`), the dataloader extracts the HER2 expression grade directly from the filename suffix:

- `*_0.png` or `*_0+.png` → class `0`
- `*_1+.png` → class `1`
- `*_2+.png` → class `2`
- `*_3+.png` → class `3`

Files without a trailing grade suffix default to label `-1` and are automatically ignored by the auxiliary HER2 classification loss.

## 2. Creating Side-by-Side Training Pairs

Run the pairing utility inside `PyramidPix2pix/` to merge `A` and `B` images horizontally into `./datasets/BCI`:

```bash
cd PyramidPix2pix
python datasets/combine_A_and_B.py --fold_A /path/to/data/A --fold_B /path/to/data/B --fold_AB ./datasets/BCI
```

This generates `./datasets/BCI/train/` and `./datasets/BCI/test/`, ready for `train.py` and `test.py`.
