import argparse
import os
import re
from collections import defaultdict

import cv2 as cv
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

# Ruifrok & Johnston RGB-to-HED stain matrix (rows: Hematoxylin, Eosin, DAB)
_HED_FROM_RGB_MATRIX = np.linalg.inv(
    np.array(
        [
            [0.650, 0.704, 0.286],
            [0.072, 0.990, 0.110],
            [0.268, 0.570, 0.776],
        ],
        dtype=np.float64,
    )
)


def parse_opt():
    parser = argparse.ArgumentParser(description='Evaluate virtual IHC generation results')
    parser.add_argument('--result_path', type=str, default='./results/pyramidpix2pix', help='results saved path')
    parser.add_argument('--phase_dir', type=str, default='test_latest/images', help='relative directory containing fake_B and real_B images')
    parser.add_argument('--dab_threshold', type=float, default=0.15, help='DAB optical-density threshold for positive stain IoU')
    parser.add_argument('--no_fid', action='store_true', help='skip FID calculation')
    parser.add_argument('--no_lpips', action='store_true', help='skip LPIPS calculation')
    return parser.parse_args()


def compute_ssim(fake_bgr, real_bgr):
    """Compute SSIM across scikit-image versions (channel_axis vs multichannel)."""
    try:
        return structural_similarity(fake_bgr, real_bgr, channel_axis=-1, data_range=255)
    except TypeError:
        return structural_similarity(fake_bgr, real_bgr, multichannel=True)


def extract_dab_channel(bgr_img):
    """Extract DAB biomarker stain concentration map via RGB->HED color deconvolution."""
    rgb = cv.cvtColor(bgr_img, cv.COLOR_BGR2RGB).astype(np.float64) / 255.0
    rgb = np.clip(rgb, 1e-6, 1.0)
    od = -np.log(rgb) / np.log(10.0)
    hed = od @ _HED_FROM_RGB_MATRIX
    return np.clip(hed[:, :, 2], 0.0, None)


def compute_dab_metrics(fake_bgr, real_bgr, threshold=0.15):
    """Compute DAB correlation, DAB MAE, and positive-stain IoU between fake and real IHC."""
    fake_dab = extract_dab_channel(fake_bgr)
    real_dab = extract_dab_channel(real_bgr)

    dab_mae = float(np.mean(np.abs(fake_dab - real_dab)))

    fake_flat = fake_dab.ravel()
    real_flat = real_dab.ravel()
    if np.std(fake_flat) < 1e-8 or np.std(real_flat) < 1e-8:
        dab_corr = 0.0
    else:
        dab_corr = float(np.corrcoef(fake_flat, real_flat)[0, 1])

    fake_mask = fake_dab >= threshold
    real_mask = real_dab >= threshold
    union = np.logical_or(fake_mask, real_mask).sum()
    if union == 0:
        dab_iou = 1.0
    else:
        dab_iou = float(np.logical_and(fake_mask, real_mask).sum() / union)

    return dab_corr, dab_mae, dab_iou


def parse_her2_grade(filename):
    """Extract HER2 grade label ('0', '1+', '2+', '3+') from BCI filename if present."""
    stem = os.path.splitext(filename)[0].replace('_fake_B', '').replace('_real_B', '')
    match = re.search(r'(?:^|_)([0-3]\+?)$', stem)
    return match.group(1) if match else 'unknown'


def compute_fid(fake_paths, real_paths, batch_size=16):
    """Compute Frechet Inception Distance if torch, torchvision, and scipy are available."""
    try:
        import torch
        import torchvision.transforms as T
        from PIL import Image
        from scipy import linalg
        from torchvision.models import Inception_V3_Weights, inception_v3
    except Exception as exc:
        print(f"Skipping FID (optional dependencies unavailable: {exc})")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False).to(device)
    except Exception as exc:
        print(f"Skipping FID (could not load InceptionV3 weights: {exc})")
        return None
    model.fc = torch.nn.Identity()
    model.eval()

    transform = T.Compose([
        T.Resize((299, 299)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def get_activations(paths):
        feats = []
        with torch.no_grad():
            for i in range(0, len(paths), batch_size):
                batch = torch.stack([transform(Image.open(p).convert('RGB')) for p in paths[i:i + batch_size]]).to(device)
                feats.append(model(batch).cpu().numpy())
        return np.concatenate(feats, axis=0)

    act_fake = get_activations(fake_paths)
    act_real = get_activations(real_paths)

    mu1, sigma1 = np.mean(act_fake, axis=0), np.cov(act_fake, rowvar=False)
    mu2, sigma2 = np.mean(act_real, axis=0), np.cov(act_real, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def compute_lpips(fake_paths, real_paths):
    """Compute average LPIPS perceptual distance if lpips and torch are installed."""
    try:
        import lpips
        import torch
        import torchvision.transforms as T
        from PIL import Image
    except Exception:
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        loss_fn = lpips.LPIPS(net='alex').to(device)
    except Exception as exc:
        print(f"Skipping LPIPS (could not initialize model: {exc})")
        return None
    loss_fn.eval()

    to_tensor = T.Compose([T.ToTensor(), T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    scores = []
    with torch.no_grad():
        for fp, rp in zip(fake_paths, real_paths):
            f_t = to_tensor(Image.open(fp).convert('RGB')).unsqueeze(0).to(device)
            r_t = to_tensor(Image.open(rp).convert('RGB')).unsqueeze(0).to(device)
            scores.append(float(loss_fn(f_t, r_t).item()))
    return sum(scores) / len(scores) if scores else None


def evaluate_results(opt):
    img_dir = os.path.join(opt.result_path, opt.phase_dir)
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Result image directory not found: {img_dir}")

    metrics = defaultdict(list)
    by_grade = defaultdict(lambda: defaultdict(list))
    fake_paths, real_paths = [], []

    for fname in tqdm(sorted(os.listdir(img_dir))):
        if 'fake_B' not in fname:
            continue
        fake_path = os.path.join(img_dir, fname)
        real_path = os.path.join(img_dir, fname.replace('fake_B', 'real_B'))
        if not os.path.exists(real_path):
            continue
        try:
            fake = cv.imread(fake_path)
            real = cv.imread(real_path)
            if fake is None or real is None:
                raise ValueError('Failed to decode image')

            psnr_val = float(peak_signal_noise_ratio(fake, real, data_range=255))
            ssim_val = float(compute_ssim(fake, real))
            dab_corr, dab_mae, dab_iou = compute_dab_metrics(fake, real, threshold=opt.dab_threshold)

            grade = parse_her2_grade(fname)
            for key, val in [
                ('psnr', psnr_val),
                ('ssim', ssim_val),
                ('dab_corr', dab_corr),
                ('dab_mae', dab_mae),
                ('dab_iou', dab_iou),
            ]:
                metrics[key].append(val)
                by_grade[grade][key].append(val)

            fake_paths.append(fake_path)
            real_paths.append(real_path)
        except Exception as exc:
            print(f"there is something wrong with {fname}: {exc}")

    if not metrics['psnr']:
        print("No valid fake_B/real_B image pairs found.")
        return

    n = len(metrics['psnr'])
    print(f"\nEvaluated {n} image pairs from {img_dir}")
    print(f"The average psnr is {sum(metrics['psnr']) / n:.4f}")
    print(f"The average ssim is {sum(metrics['ssim']) / n:.4f}")
    print(f"The average DAB Pearson r is {sum(metrics['dab_corr']) / n:.4f}")
    print(f"The average DAB MAE is {sum(metrics['dab_mae']) / n:.4f}")
    print(f"The average DAB IoU is {sum(metrics['dab_iou']) / n:.4f}")

    if not opt.no_fid and len(fake_paths) >= 2:
        fid_val = compute_fid(fake_paths, real_paths)
        if fid_val is not None:
            print(f"FID: {fid_val:.4f}")

    if not opt.no_lpips:
        lpips_val = compute_lpips(fake_paths, real_paths)
        if lpips_val is not None:
            print(f"Average LPIPS: {lpips_val:.4f}")

    if len(by_grade) > 1 or 'unknown' not in by_grade:
        print("\nPer-HER2-grade breakdown:")
        for grade in sorted(by_grade.keys()):
            g = by_grade[grade]
            cnt = len(g['psnr'])
            print(
                f"  HER2 [{grade}] (n={cnt}): "
                f"PSNR={sum(g['psnr'])/cnt:.3f}, "
                f"SSIM={sum(g['ssim'])/cnt:.4f}, "
                f"DAB_r={sum(g['dab_corr'])/cnt:.4f}, "
                f"DAB_IoU={sum(g['dab_iou'])/cnt:.4f}"
            )


if __name__ == '__main__':
    evaluate_results(parse_opt())
