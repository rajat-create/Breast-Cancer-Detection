# Breast Cancer Detection — Virtual H&E to IHC (HER2) Staining

A standalone deep learning pipeline for converting standard **H&E (Hematoxylin & Eosin)** breast cancer histopathology images into virtual **IHC (HER2)** stained images.

Designed and maintained by **Rajat Kumar Majumdar** ([rajat-create](https://github.com/rajat-create)), this project combines multi-scale pyramid supervision with **SimAM parameter-free attention**, **Adaptive Supervised PatchNCE (ASP)** contrastive learning, **differentiable SSIM** structural loss, **HER2 grade guidance (`0`, `1+`, `2+`, `3+`)**, and **DAB stain deconvolution evaluation** to produce sharp, clinically faithful virtual IHC stains even when H&E and IHC tissue slices are imperfectly aligned.

![Dataset Preview](imgs/datasetpreview6.png)

---

## 1. Architecture & Key Capabilities

In histopathology workflows, paired H&E and IHC images are typically acquired from adjacent serial tissue sections rather than the exact same cell layer, causing spatial misalignment. Pure pixel-wise losses tend to blur cellular membranes and distort brown DAB biomarker expression. This pipeline addresses those challenges with modular components:

| Component / Mode | Mechanism | Purpose | CLI Flag |
| :--- | :--- | :--- | :--- |
| **Multi-Scale Pyramid Loss** | Gaussian-blurred multi-octave $L_1$ loss (`L1_L2_L3_L4`) | Preserves global color and coarse tissue layout | `--pattern L1_L2_L3_L4` |
| **SimAM-ResNet Generator** | Parameter-free 3D energy-based attention inside ResNet blocks | Highlights salient nuclei and cell membranes | `--netG simam_resnet_9blocks` |
| **Differentiable SSIM Loss** | 2D Gaussian-window structural similarity loss | Improves local contrast, luminance, and sharpness | `--pattern ..._ssim_...` |
| **Adaptive Supervised PatchNCE (ASP)** | Multi-layer patch contrastive loss with cosine confidence scheduling | Sharpens cellular texture and resists slice misalignment | `--pattern ..._ASP_...` |
| **Auxiliary HER2 Classifier** | 4-class CNN predicting HER2 grade (`0`, `1+`, `2+`, `3+`) from IHC | Enforces clinically accurate stain intensity per grade | `--pattern ..._her2` |

---

## 2. Project Structure

```text
Breast-Cancer-Detection/
├── LICENSE                       # MIT License (Rajat Kumar Majumdar)
├── README.md                     # Project overview and usage guide
├── REQUIREMENTS.md               # Hardware, software, and dataset requirements
├── download_dataset.md           # Dataset format and pairing instructions
├── pyproject.toml                # Python package metadata (PEP 621)
├── setup.py                      # Setuptools build configuration
├── requirements.txt              # Top-level dependency pointer
├── imgs/                         # Architecture diagrams and sample outputs
└── PyramidPix2pix/
    ├── train.py                  # Training entry point
    ├── test.py                   # Inference and HTML gallery generation
    ├── evaluate.py               # Quantitative scoring (PSNR, SSIM, DAB, FID, LPIPS)
    ├── requirements.txt          # Core and evaluation dependencies
    ├── data/
    │   └── aligned_dataset.py    # Paired {H&E, IHC} loader + HER2 grade parser
    ├── datasets/
    │   ├── combine_A_and_B.py    # Merges A and B folders into paired AB images
    │   └── make_dataset_aligned.py
    ├── models/
    │   ├── base_model.py         # Checkpoint, scheduler, and device lifecycle
    │   ├── networks.py           # SimAM-ResNet, PatchSampleF, ASPLoss, SSIMLoss, HER2 CNN
    │   └── pix2pix_model.py      # Full conditional GAN + pyramid + ASP + HER2 pipeline
    ├── options/
    │   ├── base_options.py       # Shared CLI flags
    │   ├── train_options.py      # Training CLI flags
    │   └── test_options.py       # Testing CLI flags
    └── util/
        ├── html.py               # HTML visualization report builder
        ├── image_pool.py         # Image replay buffer
        ├── util.py               # Tensor/image conversion and directory helpers
        └── visualizer.py         # Console logging and Visdom/HTML display
```

---

## 3. Setup & Dataset Preparation

See [REQUIREMENTS.md](REQUIREMENTS.md) for detailed hardware, Python, and package specifications.

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Prepare Paired Data

1. Organize your H&E images under `data/A/{train,test}` and corresponding IHC images under `data/B/{train,test}` with matching filenames (see [download_dataset.md](download_dataset.md) for details).
2. Combine the paired domains side-by-side:

```bash
cd PyramidPix2pix
python datasets/combine_A_and_B.py --fold_A /path/to/data/A --fold_B /path/to/data/B --fold_AB ./datasets/BCI
```

> **Tip:** Filenames ending with `_0`, `_0+`, `_1+`, `_2+`, or `_3+` (for example, `00000_train_1+.png`) automatically supply the HER2 grade label when training with `her2` in `--pattern`.

---

## 4. Training

### Recommended Configuration (`1024x1024`)

```bash
cd PyramidPix2pix
python train.py --dataroot ./datasets/BCI --name bci_upgraded --netG simam_resnet_9blocks --pattern L1_ssim_ASP_her2 --gpu_ids 0
```

### Lower VRAM Configuration (`512x512` Random Crops)

```bash
python train.py --dataroot ./datasets/BCI --name bci_upgraded_512 --netG simam_resnet_9blocks --pattern L1_ssim_ASP_her2 --preprocess crop --crop_size 512 --gpu_ids 0
```

### Pyramid Baseline Configuration

```bash
python train.py --dataroot ./datasets/BCI --name pyramidpix2pix --netG resnet_9blocks --pattern L1_L2_L3_L4 --gpu_ids 0
```

### Key Training & Model Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--netG` | `resnet_9blocks` | Generator (`simam_resnet_9blocks`, `simam_resnet_6blocks`, `resnet_9blocks`, `unet_256`, `attention_unet_32`) |
| `--netD` | `basic` | Discriminator (`basic` 70x70 PatchGAN, `n_layers`, `pixel`, `conv`) |
| `--pattern` | `L1_L2_L3_L4` | Active loss tokens (`L1`, `L2`, `L3`, `L4`, `ssim`, `ASP`, `NCE`, `her2`, `noGAN`, `sobel`, `fft`) |
| `--lambda_L1` | `25.0` | Weight of pixel-level $L_1$ reconstruction loss |
| `--lambda_SSIM` | `5.0` | Weight of structural `SSIM` loss (active when `ssim` is in `--pattern`) |
| `--lambda_NCE` | `1.0` | Weight of source-to-output PatchNCE loss (active when `ASP` or `NCE` is in `--pattern`) |
| `--lambda_ASP` | `1.0` | Weight of adaptive target PatchNCE loss (active when `ASP` is in `--pattern`) |
| `--lambda_HER2` | `1.0` | Weight of auxiliary HER2 grade classification loss (active when `her2` is in `--pattern`) |
| `--asp_schedule` | `linear` | Confidence weighting schedule for ASP (`linear`, `exp`, `none`) |
| `--gpu_ids` | `0` | CUDA device IDs (`0`, `0,1`, or `-1` for CPU) |

---

## 5. Inference & Testing

```bash
cd PyramidPix2pix
python test.py --dataroot ./datasets/BCI --name bci_upgraded --netG simam_resnet_9blocks --gpu_ids 0
```

For `512x512` evaluation crops, add `--preprocess crop --crop_size 512`. Generated outputs and an HTML comparison gallery are written to `./results/<name>/test_latest/images/`.

---

## 6. Quantitative Evaluation

```bash
cd PyramidPix2pix
python evaluate.py --result_path ./results/bci_upgraded
```

Optional flags: `--phase_dir test_latest/images`, `--dab_threshold 0.15`, `--no_fid`, `--no_lpips`.

### Supported Metrics

| Metric | Direction | What It Evaluates |
| :--- | :---: | :--- |
| **PSNR** | Higher is better | Pixel-level reconstruction fidelity against ground-truth IHC |
| **SSIM** | Higher is better | Structural, luminance, and contrast preservation |
| **DAB Correlation ($r$)** | Higher is better | Spatial alignment of brown HER2 DAB stain concentration |
| **DAB MAE** | Lower is better | Mean absolute error in deconvolved DAB optical density |
| **DAB IoU** | Higher is better | Overlap between thresholded positive-stain biomarker regions |
| **FID** | Lower is better | Distribution-level visual realism via InceptionV3 features |
| **LPIPS** | Lower is better | Perceptual distance using deep AlexNet features |
| **Per-HER2 Breakdown** | — | Stratified scores across grades `0`, `1+`, `2+`, and `3+` |

---

## 7. Architecture & Sample Visuals

![Pipeline Framework](imgs/framework.png)

![Visual Comparison](imgs/results1.png)

| | |
| :---: | :---: |
| ![Sample Result 2](imgs/results2.png) | ![Sample Result 3](imgs/results3.png) |
| ![Sample Result 4](imgs/results4.png) | ![Sample Result 5](imgs/results5.png) |

---

## 8. Author & License

- **Author:** Rajat Kumar Majumdar ([GitHub](https://github.com/rajat-create))
- **License:** Released under the [MIT License](LICENSE).
