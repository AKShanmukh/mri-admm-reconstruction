# Compressed-Sensing MRI Reconstruction with ADMM

MRI scans are slow because the scanner has to sample the whole k-space (the image's 2D Fourier transform). This
project reconstructs a brain MRI from only 20–40 % of the k-space samples, and compares two sampling patterns.

![Masks and reconstructions](images/mask_reconstruction_comparison.png)

## How it works

1. Take the image's centred 2D FFT and keep only part of it using a sampling mask:
   - **random**: uniform random samples plus a small fully-sampled centre;
   - **adaptive**: samples drawn from a Gaussian centred on low frequencies, where most of the image energy is.
2. Reconstruct by solving `min_x ½‖M F x − y‖² + λ‖x‖₁` with ADMM (λ = 0.02, ρ = 1, up to 100 iterations).
   The x-update has a closed form in k-space and the sparsity step is soft-thresholding.
3. Optionally clean the result with a rank-50 SVD truncation.
4. Score every result against the full image with PSNR and SSIM.

## Results

| Sampling | Random mask PSNR / SSIM | Adaptive mask PSNR / SSIM |
|---|---|---|
| 20 % | 28.0 dB / 0.795 | **32.2 dB / 0.885** |
| 30 % | 33.9 dB / 0.907 | 34.0 dB / 0.918 |
| 40 % | 36.7 dB / 0.976 | 35.1 dB / 0.940 |

The adaptive mask helps most when samples are scarce (+4.2 dB at 20 %). At 40 % the random mask catches up and
overtakes it, because it covers more high-frequency detail. SVD denoising did not improve PSNR on this image.

![PSNR vs sampling rate](images/psnr_comparison_admm.png)

## Run it

```bash
pip install -r requirements.txt
python mri_admm_reconstruction.py    # uses mri.png if present, otherwise a synthetic phantom
pytest test_reconstruction.py
```

Figures are written to `output/`. The project abstract is in `docs/abstract.pdf`.
