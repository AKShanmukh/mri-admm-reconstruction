import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


# =========================================================
# 1. LOAD IMAGE
# =========================================================
def load_grayscale_image(path, size=(256, 256)):
    img = Image.open(path).convert("L")
    img = img.resize(size)
    img = np.array(img, dtype=np.float64) / 255.0
    return img


# =========================================================
# 2. CENTERED FFT AND IFFT
# =========================================================
def fft2c(img):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))


def ifft2c(kspace):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(kspace)))


# =========================================================
# 3A. RANDOM MASK
# =========================================================
def create_random_mask(shape, sampling_rate=0.3, keep_center_fraction=0.08, seed=42):
    np.random.seed(seed)
    m, n = shape

    mask = np.random.rand(m, n) < sampling_rate

    # fully keep central k-space
    cm, cn = m // 2, n // 2
    wm = int(m * keep_center_fraction / 2)
    wn = int(n * keep_center_fraction / 2)
    mask[cm - wm:cm + wm, cn - wn:cn + wn] = 1

    return mask.astype(np.float64)


# =========================================================
# 3B. ADAPTIVE MASK
# =========================================================
def create_adaptive_mask(shape, sampling_rate=0.3, keep_center_fraction=0.08, alpha=4.0, seed=42):
    """
    Adaptive mask:
    Higher probability near center of k-space
    Lower probability away from center
    """
    np.random.seed(seed)
    m, n = shape
    cy, cx = m // 2, n // 2

    y, x = np.ogrid[:m, :n]
    dist = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    dist = dist / dist.max()

    # Gaussian-like center-focused probability
    prob_map = np.exp(-alpha * dist**2)

    # Scale so average probability ~ sampling_rate
    prob_map = prob_map / prob_map.mean()
    prob_map = prob_map * sampling_rate
    prob_map = np.clip(prob_map, 0, 1)

    mask = np.random.rand(m, n) < prob_map

    # force center region to be fully sampled
    wm = int(m * keep_center_fraction / 2)
    wn = int(n * keep_center_fraction / 2)
    mask[cy - wm:cy + wm, cx - wn:cx + wn] = 1

    return mask.astype(np.float64), prob_map


# =========================================================
# 4. SOFT THRESHOLDING
# =========================================================
def soft_threshold(x, threshold):
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)


# =========================================================
# 5. L2 BASELINE
# =========================================================
def l2_baseline_reconstruction(y):
    return np.real(ifft2c(y))


# =========================================================
# 6. ADMM RECONSTRUCTION
# min_x  0.5 || M F x - y ||_2^2 + lambda ||x||_1
# =========================================================
def admm_mri_reconstruction(y, mask, lam=0.02, rho=1.0, max_iter=100, tol=1e-5):
    x = np.real(ifft2c(y))
    z = x.copy()
    u = np.zeros_like(x)

    cost_history = []

    for it in range(max_iter):
        x_old = x.copy()

        # x-update
        v = z - u
        Fv = fft2c(v)

        numerator = mask * y + rho * Fv
        denominator = mask + rho
        X = numerator / denominator
        x = np.real(ifft2c(X))

        # z-update
        z = soft_threshold(x + u, lam / rho)

        # u-update
        u = u + (x - z)

        # cost
        data_term = 0.5 * np.linalg.norm(mask * fft2c(x) - y) ** 2
        sparsity_term = lam * np.sum(np.abs(z))
        cost_history.append(data_term + sparsity_term)

        rel_change = np.linalg.norm(x - x_old) / (np.linalg.norm(x_old) + 1e-12)
        if rel_change < tol:
            print(f"Converged at iteration {it+1}")
            break

    return x, z, cost_history


# =========================================================
# 7. SVD DENOISING
# =========================================================
def svd_denoise(img, rank=50):
    U, S, Vt = np.linalg.svd(img, full_matrices=False)
    S_new = np.zeros_like(S)
    S_new[:rank] = S[:rank]
    return U @ np.diag(S_new) @ Vt


# =========================================================
# 8. EVALUATE A GIVEN MASK
# =========================================================
def run_pipeline_for_mask(original, kspace_full, mask, lam=0.02, rho=1.0, svd_rank=50):
    kspace_under = mask * kspace_full

    recon_l2 = l2_baseline_reconstruction(kspace_under)

    recon_admm, _, cost_history = admm_mri_reconstruction(
        y=kspace_under,
        mask=mask,
        lam=lam,
        rho=rho,
        max_iter=100,
        tol=1e-5
    )

    recon_svd = svd_denoise(recon_admm, rank=svd_rank)

    recon_l2 = np.clip(recon_l2, 0, 1)
    recon_admm = np.clip(recon_admm, 0, 1)
    recon_svd = np.clip(recon_svd, 0, 1)

    metrics = {
        "PSNR L2": psnr(original, recon_l2, data_range=1.0),
        "PSNR ADMM": psnr(original, recon_admm, data_range=1.0),
        "PSNR SVD": psnr(original, recon_svd, data_range=1.0),
        "SSIM L2": ssim(original, recon_l2, data_range=1.0),
        "SSIM ADMM": ssim(original, recon_admm, data_range=1.0),
        "SSIM SVD": ssim(original, recon_svd, data_range=1.0),
    }

    return {
        "kspace_under": kspace_under,
        "recon_l2": recon_l2,
        "recon_admm": recon_admm,
        "recon_svd": recon_svd,
        "cost_history": cost_history,
        "metrics": metrics
    }


# =========================================================
# 9. MAIN
# =========================================================
def main():
    image_path = "mri.png"

    import os
    if not os.path.exists(image_path):
        print(f"Warning: Image file '{image_path}' not found. Generating a synthetic mathematical MRI phantom...")
        # Create a blank image
        phantom = np.zeros((256, 256), dtype=np.float64)
        y, x = np.ogrid[:256, :256]
        cy, cx = 128, 128
        
        # Draw some ellipses of different intensities
        # Outer head ellipse
        mask_outer = ((y - cy) / 100) ** 2 + ((x - cx) / 80) ** 2 <= 1.0
        phantom[mask_outer] = 0.8
        
        # Inner brain structure 1
        mask_inner1 = ((y - cy) / 80) ** 2 + ((x - cx) / 60) ** 2 <= 1.0
        phantom[mask_inner1] = 0.2
        
        # Ventricles
        mask_v1 = ((y - cy + 20) / 20) ** 2 + ((x - cx - 20) / 10) ** 2 <= 1.0
        phantom[mask_v1] = 0.9
        mask_v2 = ((y - cy + 20) / 20) ** 2 + ((x - cx + 20) / 10) ** 2 <= 1.0
        phantom[mask_v2] = 0.9
        
        # Tumour/lesion
        mask_lesion = ((y - cy - 40) / 15) ** 2 + ((x - cx - 15) / 15) ** 2 <= 1.0
        phantom[mask_lesion] = 0.7
        
        # Save as mri.png
        from PIL import Image
        img_to_save = Image.fromarray((phantom * 255).astype(np.uint8))
        img_to_save.save(image_path)

    original = load_grayscale_image(image_path, size=(256, 256))
    kspace_full = fft2c(original)

    sampling_rates = [0.2, 0.3, 0.4]

    results = []
    cost_histories_random = {}
    cost_histories_adaptive = {}

    # For displaying mask/reconstruction comparison
    fig, axes = plt.subplots(len(sampling_rates), 8, figsize=(28, 12))

    for i, sr in enumerate(sampling_rates):
        print(f"\n========== Sampling Rate: {int(sr*100)}% ==========")

        # RANDOM MASK
        random_mask = create_random_mask(
            original.shape,
            sampling_rate=sr,
            keep_center_fraction=0.08,
            seed=42
        )
        random_actual = 100 * np.mean(random_mask)

        # ADAPTIVE MASK
        adaptive_mask, prob_map = create_adaptive_mask(
            original.shape,
            sampling_rate=sr,
            keep_center_fraction=0.08,
            alpha=4.0,
            seed=42
        )
        adaptive_actual = 100 * np.mean(adaptive_mask)

        print(f"Random actual sampling   = {random_actual:.2f}%")
        print(f"Adaptive actual sampling = {adaptive_actual:.2f}%")

        # Run random pipeline
        out_random = run_pipeline_for_mask(
            original, kspace_full, random_mask,
            lam=0.02, rho=1.0, svd_rank=50
        )

        # Run adaptive pipeline
        out_adaptive = run_pipeline_for_mask(
            original, kspace_full, adaptive_mask,
            lam=0.02, rho=1.0, svd_rank=50
        )

        cost_histories_random[f"{int(sr*100)}%"] = out_random["cost_history"]
        cost_histories_adaptive[f"{int(sr*100)}%"] = out_adaptive["cost_history"]

        mr = out_random["metrics"]
        ma = out_adaptive["metrics"]

        results.append({
            "Sampling Rate": f"{int(sr*100)}%",
            "Random Actual %": round(random_actual, 2),
            "Adaptive Actual %": round(adaptive_actual, 2),

            "Random PSNR L2": round(mr["PSNR L2"], 2),
            "Random PSNR ADMM": round(mr["PSNR ADMM"], 2),
            "Random PSNR SVD": round(mr["PSNR SVD"], 2),
            "Random SSIM L2": round(mr["SSIM L2"], 4),
            "Random SSIM ADMM": round(mr["SSIM ADMM"], 4),
            "Random SSIM SVD": round(mr["SSIM SVD"], 4),

            "Adaptive PSNR L2": round(ma["PSNR L2"], 2),
            "Adaptive PSNR ADMM": round(ma["PSNR ADMM"], 2),
            "Adaptive PSNR SVD": round(ma["PSNR SVD"], 2),
            "Adaptive SSIM L2": round(ma["SSIM L2"], 4),
            "Adaptive SSIM ADMM": round(ma["SSIM ADMM"], 4),
            "Adaptive SSIM SVD": round(ma["SSIM SVD"], 4),
        })

        # DISPLAY ROW
        axes[i, 0].imshow(random_mask, cmap="gray")
        axes[i, 0].set_title(f"Random Mask\n{int(sr*100)}%")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(adaptive_mask, cmap="gray")
        axes[i, 1].set_title(f"Adaptive Mask\n{int(sr*100)}%")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(prob_map, cmap="hot")
        axes[i, 2].set_title("Adaptive\nProbability Map")
        axes[i, 2].axis("off")

        axes[i, 3].imshow(out_random["recon_admm"], cmap="gray")
        axes[i, 3].set_title(
            f"Random ADMM\nPSNR={mr['PSNR ADMM']:.2f}\nSSIM={mr['SSIM ADMM']:.3f}"
        )
        axes[i, 3].axis("off")

        axes[i, 4].imshow(out_adaptive["recon_admm"], cmap="gray")
        axes[i, 4].set_title(
            f"Adaptive ADMM\nPSNR={ma['PSNR ADMM']:.2f}\nSSIM={ma['SSIM ADMM']:.3f}"
        )
        axes[i, 4].axis("off")

        axes[i, 5].imshow(out_random["recon_svd"], cmap="gray")
        axes[i, 5].set_title(
            f"Random SVD\nPSNR={mr['PSNR SVD']:.2f}\nSSIM={mr['SSIM SVD']:.3f}"
        )
        axes[i, 5].axis("off")

        axes[i, 6].imshow(out_adaptive["recon_svd"], cmap="gray")
        axes[i, 6].set_title(
            f"Adaptive SVD\nPSNR={ma['PSNR SVD']:.2f}\nSSIM={ma['SSIM SVD']:.3f}"
        )
        axes[i, 6].axis("off")

        # Difference image between adaptive and random ADMM
        diff = np.abs(out_adaptive["recon_admm"] - out_random["recon_admm"])
        axes[i, 7].imshow(diff, cmap="gray")
        axes[i, 7].set_title("Difference\n|Adaptive - Random|")
        axes[i, 7].axis("off")

    plt.tight_layout()
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/mask_reconstruction_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 10. SHOW ORIGINAL AND FULL K-SPACE
    # =====================================================
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original MRI Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(np.log(1 + np.abs(kspace_full)), cmap="gray")
    plt.title("Full k-space")
    plt.axis("off")

    plt.tight_layout()
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/original_and_kspace.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 11. RESULTS TABLE
    # =====================================================
    df = pd.DataFrame(results)
    print("\nFull Comparison Table:")
    print(df)

    # Smaller summary table
    summary_df = df[[
        "Sampling Rate",
        "Random PSNR ADMM", "Adaptive PSNR ADMM",
        "Random SSIM ADMM", "Adaptive SSIM ADMM",
        "Random PSNR SVD", "Adaptive PSNR SVD",
        "Random SSIM SVD", "Adaptive SSIM SVD"
    ]]
    print("\nSummary Comparison Table:")
    print(summary_df)

    # =====================================================
    # 12. PLOT PSNR COMPARISON (ADMM)
    # =====================================================
    sampling_percent = [20, 30, 40]

    plt.figure(figsize=(8, 5))
    plt.plot(sampling_percent, df["Random PSNR ADMM"].values, marker='o', label='Random ADMM')
    plt.plot(sampling_percent, df["Adaptive PSNR ADMM"].values, marker='o', label='Adaptive ADMM')
    plt.xlabel("Sampling Rate (%)")
    plt.ylabel("PSNR (dB)")
    plt.title("PSNR Comparison: Random vs Adaptive (ADMM)")
    plt.legend()
    plt.grid(True)
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/psnr_comparison_admm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 13. PLOT SSIM COMPARISON (ADMM)
    # =====================================================
    plt.figure(figsize=(8, 5))
    plt.plot(sampling_percent, df["Random SSIM ADMM"].values, marker='o', label='Random ADMM')
    plt.plot(sampling_percent, df["Adaptive SSIM ADMM"].values, marker='o', label='Adaptive ADMM')
    plt.xlabel("Sampling Rate (%)")
    plt.ylabel("SSIM")
    plt.title("SSIM Comparison: Random vs Adaptive (ADMM)")
    plt.legend()
    plt.grid(True)
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/ssim_comparison_admm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 14. PLOT PSNR COMPARISON (SVD)
    # =====================================================
    plt.figure(figsize=(8, 5))
    plt.plot(sampling_percent, df["Random PSNR SVD"].values, marker='o', label='Random SVD')
    plt.plot(sampling_percent, df["Adaptive PSNR SVD"].values, marker='o', label='Adaptive SVD')
    plt.xlabel("Sampling Rate (%)")
    plt.ylabel("PSNR (dB)")
    plt.title("PSNR Comparison: Random vs Adaptive (SVD)")
    plt.legend()
    plt.grid(True)
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/psnr_comparison_svd.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 15. PLOT SSIM COMPARISON (SVD)
    # =====================================================
    plt.figure(figsize=(8, 5))
    plt.plot(sampling_percent, df["Random SSIM SVD"].values, marker='o', label='Random SVD')
    plt.plot(sampling_percent, df["Adaptive SSIM SVD"].values, marker='o', label='Adaptive SVD')
    plt.xlabel("Sampling Rate (%)")
    plt.ylabel("SSIM")
    plt.title("SSIM Comparison: Random vs Adaptive (SVD)")
    plt.legend()
    plt.grid(True)
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/ssim_comparison_svd.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 16. ADMM COST HISTORY - RANDOM
    # =====================================================
    plt.figure(figsize=(8, 5))
    for key, history in cost_histories_random.items():
        plt.plot(history, label=key)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title("ADMM Cost History - Random Mask")
    plt.legend(title="Sampling Rate")
    plt.grid(True)
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/cost_history_random.png", dpi=150, bbox_inches="tight")
    plt.close()

    # =====================================================
    # 17. ADMM COST HISTORY - ADAPTIVE
    # =====================================================
    plt.figure(figsize=(8, 5))
    for key, history in cost_histories_adaptive.items():
        plt.plot(history, label=key)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title("ADMM Cost History - Adaptive Mask")
    plt.legend(title="Sampling Rate")
    plt.grid(True)
    os.makedirs("output", exist_ok=True)
    plt.savefig("output/cost_history_adaptive.png", dpi=150, bbox_inches="tight")
    plt.close()


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()