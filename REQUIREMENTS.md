# Project Requirements

This document specifies the system, software, and dataset requirements for setting up, training, testing, and evaluating the **Breast Cancer H&E → IHC (HER2) Virtual Staining** project.

---

## 1. System & Hardware Requirements

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 or Linux | Ubuntu 20.04+ / Windows 10/11 |
| **Python** | Python 3.8+ | Python 3.9 – 3.11 |
| **CPU / RAM** | 4-core CPU, 16 GB RAM | 8+ core CPU, 32 GB RAM |
| **GPU (VRAM)** | NVIDIA GPU with 8 GB VRAM (use `--crop_size 512`) | NVIDIA GPU with 16–32 GB VRAM (for full `1024x1024` images) |
| **Disk Space** | ~15 GB free (code + dataset + outputs) | ~30+ GB free (including checkpoints & test results) |

> **Note:** CPU-only execution (`--gpu_ids -1`) is supported for smoke tests and metric evaluation, while training on full-resolution pathology tiles requires a CUDA-enabled NVIDIA GPU.

---

## 2. Python Package Requirements

Install all dependencies from the project root or `PyramidPix2pix/`:

```bash
pip install -r requirements.txt
```

| Package | Version / Note | Used For |
| :--- | :--- | :--- |
| `torch` | `>=1.4.0` (CUDA build recommended) | Core deep learning framework |
| `torchvision` | `>=0.5.0` | Image transforms and InceptionV3 (for FID) |
| `numpy` | Latest stable | Array math and HED stain deconvolution |
| `pillow` | Latest stable | Loading and saving image files |
| `dominate` | `>=2.4.0` | Generating HTML test result galleries |
| `visdom` | `>=0.1.8.8` | Live training loss and visual monitoring |
| `kornia` | Latest stable | Gaussian pyramid filtering (`L2`, `L3`, `L4` losses) |
| `opencv-contrib-python` | Latest stable | Image reading and color conversion in `evaluate.py` |
| `scikit-image` | Latest stable | PSNR and SSIM metric computation |
| `tqdm` | Latest stable | Progress bars during evaluation |
| `scipy` | Included in `requirements.txt` | Matrix square root for FID score |
| `lpips` | Included in `requirements.txt` | Perceptual similarity metric in `evaluate.py` |

---

## 3. Dataset Requirements

1. **Paired H&E and IHC Dataset:** Prepare matching H&E (`A`) and HER2 IHC (`B`) image pairs as described in [download_dataset.md](download_dataset.md).
2. **File Pairing:** Image pairs must share identical filenames and dimensions inside `train/` and `test/` folders, and be combined side-by-side via `PyramidPix2pix/datasets/combine_A_and_B.py`.
3. **HER2 Grade Labels (for `--pattern ..._her2`):** Filenames ending with a HER2 grade tag (`_0`, `_0+`, `_1+`, `_2+`, or `_3+`), such as `00000_train_1+.png`, automatically supply the class target. Samples without these tags fall back to `-1` and skip the auxiliary HER2 loss.
