import os
import glob
import copy
import numpy as np
import pandas as pd
import nibabel as nib
from skimage.metrics import structural_similarity
from tqdm import tqdm
from collections import OrderedDict

# ========== Metric Calculation Functions ==========

def mae(image, ref, mask):
    """
    Calculate Mean Absolute Error (MAE) within the brain mask.
    """
    mask = (mask > 0).astype(np.float32)
    diff = np.abs(image - ref) * mask
    if np.sum(mask) == 0:
        return np.nan
    return np.sum(diff) / np.sum(mask)

def psnr(image, ref, mask):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) within the brain mask.
    """
    mask = (mask > 0).astype(np.float32)
    diff_squared = ((image - ref) ** 2) * mask
    mask_sum = np.sum(mask)
    if mask_sum == 0:
        return float('nan')
    mse = np.sum(diff_squared) / mask_sum
    if mse == 0:
        return float('inf')
    data_range = 1.0  # Normalized intensity range [0, 1]
    return 20 * np.log10(data_range) - 10 * np.log10(mse)

def ssim(
    image,
    reference,
    mask=None,
    data_range=1.0,
    gaussian_weights=True,
    sigma=1.5,
    use_sample_covariance=True,
    K1=0.01,
    K2=0.03,
    win_size=None
):
    """
    Calculate Structural Similarity Index (SSIM) for 3D MRI volumes within a mask.
    """
    if image.ndim != 3 or reference.ndim != 3:
        raise ValueError("Input images must be 3D numpy arrays (H, W, D).")

    if mask is None:
        mask = np.ones_like(image, dtype=bool)
    else:
        mask = (mask > 0)

    image = image.astype(np.float32)
    reference = reference.astype(np.float32)

    ssim_val = structural_similarity(
        image,
        reference,
        data_range=data_range,
        gaussian_weights=gaussian_weights,
        sigma=sigma,
        use_sample_covariance=use_sample_covariance,
        K1=K1,
        K2=K2,
        win_size=win_size,
        mask=mask,
        full=False,
        channel_axis=None
    )

    return ssim_val

# ========== Image Normalization ==========

def normalize_image(img, imgres, mask):
    """
    Standardize image intensities based on brain mask statistics.
    """
    img_norm = copy.deepcopy(img)
    imgres_norm = copy.deepcopy(imgres)

    img_mean = np.mean(img[mask > 0.5])
    img_std = np.std(img[mask > 0.5])

    img_norm = (img - img_mean) / img_std * mask
    imgres_norm = (imgres - img_mean) / img_std * mask

    img_norm = (img_norm + 3) / 6
    imgres_norm = (imgres_norm + 3) / 6

    img_norm = np.clip(img_norm, 0, 1)
    imgres_norm = np.clip(imgres_norm, 0, 1)

    return img_norm, imgres_norm

# ========== Core Pipeline Function ==========

def compute_metrics(gt_file, comp_file, mask_file):
    """
    Compute MAE, PSNR, and SSIM between ground truth and target volume.
    """
    # 1. Load NIfTI volumes
    gt_data = nib.load(gt_file).get_fdata()
    comp_data = nib.load(comp_file).get_fdata()
    mask_data = nib.load(mask_file).get_fdata()

    # 2. Add channel dimension
    gt = gt_data[..., np.newaxis]
    comp = comp_data[..., np.newaxis]
    mask = mask_data[..., np.newaxis]

    # 3. Standardize image intensities
    gt_norm, comp_norm = normalize_image(gt, comp, mask)
    
    gt_3d = gt_norm[..., 0]
    comp_3d = comp_norm[..., 0]
    mask_3d = mask[..., 0]
    mask_bool = (mask_3d > 0.5)

    # 4. Calculate MAE and PSNR
    mae_val = mae(comp_3d, gt_3d, mask_3d)
    psnr_val = psnr(comp_3d, gt_3d, mask_3d)

    # 5. Calculate SSIM map and compute mean inside brain mask
    if np.sum(mask_bool) == 0:
        ssim_val = np.nan
    else:
        ssim_map = structural_similarity(
            comp_3d, 
            gt_3d, 
            data_range=1.0, 
            mask=None,
            full=True,
            win_size=None,
            channel_axis=None
        )[1]

        ssim_val = np.mean(ssim_map[mask_bool])
        
    return mae_val, psnr_val, ssim_val

# ========== Main Execution ==========

def main():
    # ========== Path Setup ==========
    # Get project root directory relative to this script location (located in 'plot/')
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dpRoot = os.path.abspath(os.path.join(script_dir, '..'))
    
    dpGT = os.path.join(dpRoot, 'data', 'test')
    dpUps = os.path.join(dpRoot, 'data_ups', 'test')
    dpPred = os.path.join(dpRoot, 'pred')
    
    # Save output CSVs in 'plot/results/'
    output_dir = os.path.join(script_dir, 'results')
    os.makedirs(output_dir, exist_ok=True)
    
    pred_pattern = 'pred-srnoise-*'

    # ========== Detect Test Subjects ==========
    gt_files = sorted(glob.glob(os.path.join(dpGT, 'sub-*_brain.nii.gz')))
    subjects = [os.path.basename(f).split('_brain.nii.gz')[0] for f in gt_files]

    print(f"Detected {len(subjects)} subjects in test dataset.")
    if len(subjects) > 0:
        print(f"Sample Subject IDs: {subjects[:3]}")

    # ========== Detect Noise Levels ==========
    noise_dirs = sorted(glob.glob(os.path.join(dpPred, pred_pattern)))
    noise_levels = sorted([os.path.basename(d).split('-')[-1] for d in noise_dirs])
    print(f"Detected prediction directories for noise levels: {noise_levels}")

    # Load pred-0.0 baseline reference if present
    pred0_files = {}
    if '0.0' in noise_levels:
        pred0_dir = os.path.join(dpPred, 'pred-srnoise-0.0')
        pred0_files = {subj: os.path.join(pred0_dir, f"{subj}_srnoise_0.0.nii.gz") for subj in subjects}

    # Data collection containers
    results_pred_vs_gt_details = []
    results_pred_vs_pred0_details = []
    results_pred_vs_gt_summary = []
    results_pred_vs_pred0_summary = []

    # ========== Evaluate Upsampled Inputs (Ups vs GT) ==========
    print(f"\nProcessing Upsampled inputs (Ups vs GT)...")

    mae_list_ups = []
    psnr_list_ups = []
    ssim_list_ups = []

    for subj in tqdm(subjects, desc="Upsampled"):
        gt_file = os.path.join(dpGT, f"{subj}_brain.nii.gz")
        mask_file = os.path.join(dpGT, f"{subj}_brain_mask.nii.gz")
        ups_file = os.path.join(dpUps, f"{subj}_brain_ups.nii.gz")

        if not os.path.exists(ups_file):
            continue

        mae_u, psnr_u, ssim_u = compute_metrics(gt_file, ups_file, mask_file)
        results_pred_vs_gt_details.append({
            "Subject": subj, "Noise": 'ups',
            "MAE": mae_u, "PSNR": psnr_u, "SSIM": ssim_u
        })
        mae_list_ups.append(mae_u)
        psnr_list_ups.append(psnr_u)
        ssim_list_ups.append(ssim_u)

    if mae_list_ups:
        results_pred_vs_gt_summary.append({
            "Noise": 'ups',
            "MAE_mean": np.mean(mae_list_ups),
            "MAE_std": np.std(mae_list_ups),
            "PSNR_mean": np.mean(psnr_list_ups),
            "PSNR_std": np.std(psnr_list_ups),
            "SSIM_mean": np.mean(ssim_list_ups),
            "SSIM_std": np.std(ssim_list_ups)
        })

    # ========== Evaluate Predictions across Noise Levels ==========
    for noise in noise_levels:
        pred_dir = os.path.join(dpPred, f'pred-srnoise-{noise}')
        print(f"\nEvaluating Model Predictions for Noise Level (Sigma={noise}):")

        mae_list_gt = []
        psnr_list_gt = []
        ssim_list_gt = []

        mae_list_pred0 = []
        psnr_list_pred0 = []
        ssim_list_pred0 = []

        for subj in tqdm(subjects, desc=f"Sigma={noise}"):
            gt_file = os.path.join(dpGT, f"{subj}_brain.nii.gz")
            mask_file = os.path.join(dpGT, f"{subj}_brain_mask.nii.gz")
            pred_file = os.path.join(pred_dir, f"{subj}_srnoise_{noise}.nii.gz")
            
            if not os.path.exists(pred_file):
                continue

            # Compare Prediction vs Ground Truth
            mae1, psnr1, ssim1 = compute_metrics(gt_file, pred_file, mask_file)
            results_pred_vs_gt_details.append({
                "Subject": subj, "Noise": noise,
                "MAE": mae1, "PSNR": psnr1, "SSIM": ssim1
            })
            mae_list_gt.append(mae1)
            psnr_list_gt.append(psnr1)
            ssim_list_gt.append(ssim1)

            # Compare Prediction vs Baseline Prediction (pred-0.0)
            if noise != '0.0' and '0.0' in noise_levels:
                pred0_file = pred0_files.get(subj)
                if pred0_file and os.path.exists(pred0_file):
                    mae2, psnr2, ssim2 = compute_metrics(pred0_file, pred_file, mask_file)
                    results_pred_vs_pred0_details.append({
                        "Subject": subj, "Noise": noise,
                        "MAE": mae2, "PSNR": psnr2, "SSIM": ssim2
                    })
                    mae_list_pred0.append(mae2)
                    psnr_list_pred0.append(psnr2)
                    ssim_list_pred0.append(ssim2)

        # Compute summary statistics (Mean and Std)
        if mae_list_gt:
            results_pred_vs_gt_summary.append({
                "Noise": noise,
                "MAE_mean": np.mean(mae_list_gt),
                "MAE_std": np.std(mae_list_gt),
                "PSNR_mean": np.mean(psnr_list_gt),
                "PSNR_std": np.std(psnr_list_gt),
                "SSIM_mean": np.mean(ssim_list_gt),
                "SSIM_std": np.std(ssim_list_gt)
            })

        if mae_list_pred0:
            results_pred_vs_pred0_summary.append({
                "Noise": noise,
                "MAE_mean": np.mean(mae_list_pred0),
                "MAE_std": np.std(mae_list_pred0),
                "PSNR_mean": np.mean(psnr_list_pred0),
                "PSNR_std": np.std(psnr_list_pred0),
                "SSIM_mean": np.mean(ssim_list_pred0),
                "SSIM_std": np.std(ssim_list_pred0)
            })

    # ========== Save CSV Exports ==========
    df1 = pd.DataFrame(results_pred_vs_gt_details)
    df2 = pd.DataFrame(results_pred_vs_pred0_details)
    df3 = pd.DataFrame(results_pred_vs_gt_summary)
    df4 = pd.DataFrame(results_pred_vs_pred0_summary)

    out1 = os.path.join(output_dir, 'metrics_pred_vs_gt.csv')
    out2 = os.path.join(output_dir, 'metrics_pred_vs_pred0.csv')
    out3 = os.path.join(output_dir, 'summary_pred_vs_gt.csv')
    out4 = os.path.join(output_dir, 'summary_pred_vs_pred0.csv')

    outputs = [
        (df1, out1),
        (df2, out2),
        (df3, out3),
        (df4, out4),
    ]
    written_files = []
    for dataframe, output_path in outputs:
        if not dataframe.empty:
            dataframe.to_csv(output_path, index=False)
            written_files.append(os.path.basename(output_path))

    print(f"\nEvaluation completed! Results exported to {output_dir}:")
    for filename in written_files:
        print(f"  - {filename}")

if __name__ == "__main__":
    main()
