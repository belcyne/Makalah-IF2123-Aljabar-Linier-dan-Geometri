# IF2123 Aljabar Linier dan Geometri Final Project
> **Camera Color Calibration and Polynomial Color Correction Matrix Estimation Using QR and Singular Value Decomposition (SVD)**

## Project Description
This paper was prepared as part of the final assignment for the IF2123 Linear Algebra and Geometry course. This project formulates camera color calibration from first principles as an overdetermined linear least-squares problem, mapping linearized device RGB measurements from standardized 24-patch ColorChecker targets into a device-independent reference space (CIE XYZ / linear sRGB).

The primary goal of this research is to perform a comparative analysis across polynomial degrees (affine degree-1, quadratic degree-2, and cubic degree-3) and matrix factorization solvers implemented from scratch in Python—comparing Normal Equations (Cholesky), Classical and Modified Gram-Schmidt QR, Householder QR, Singular Value Decomposition (SVD), Truncated SVD (TSVD), and Ridge regression. The focus is on analyzing matrix conditioning, orthogonality drift, perceptual color error ($\Delta E_{00}$), and robustness on out-of-distribution analog film scans.

## How to Run
Ensure you have **Python** installed on your device.
If you are ready, follow these steps:
1. Clone this GitHub repository to your local computer:
```bash
git clone https://github.com/belcyne/Makalah-IF2123-Aljabar-Linier-dan-Geometri.git
cd Makalah-IF2123-Aljabar-Linier-dan-Geometri
```
2. Install the required libraries:
```bash
pip install numpy scipy matplotlib
```
3. Run the main experiment script to generate the figures and quantitative results:
```bash
python src/color_calibration_experiment.py
```

## Methodology
1. Construct the polynomial design matrices $A^{(d)} \in \mathbb{R}^{N \times p}$ ($N=24$, $p \in \{4, 10, 20\}$) using a synthetic camera model with Bayer bias, channel cross-talk, and additive sensor noise ($\sigma_{\text{noise}} = 0.01$), followed by column equilibration $A_s = A^{(d)}D^{-1}$.
2. Solve the overdetermined least-squares system using from-scratch implementations of Normal Equations (Cholesky), CGS/MGS QR, Householder QR, SVD (Moore–Penrose pseudoinverse), Truncated SVD ($k=10$), and Ridge regression ($\lambda = 10^{-3}$), cross-verified against NumPy/LAPACK routines.
3. Evaluate numerical conditioning ($\kappa_2$), orthogonality drift ($\varepsilon_{\text{orth}}$), algebraic error (RMSE, MAE), perceptual error (CIEDE2000 $\Delta E_{00}$), Leave-One-Out Cross-Validation (LOOCV), and a 216-color noiseless holdout grid.
4. Perform an ill-conditioning stress test ($\kappa_2(A)$ up to $1.18 \times 10^9$), a noise sensitivity sweep ($\sigma \in [0.001, 0.04]$), and qualitative visual validation on a simulated photograph and a mixed-lighting analog film scan (`image_0c8200.jpg`).

## Repository Structure
```text
├── assets/
│   ├── fig1_before_after_comparison.png
│   ├── fig2_pipeline_diagram.png
│   ├── fig3_singular_spectrum.png
│   ├── fig4_sensitivity_tradeoff.png
│   ├── fig5_analog_stresstest.png
│   ├── fig6_colorchecker_reconstruction.png
│   ├── image_0c8200.jpg
│   ├── image_0ce6bb.jpg
│   └── TAN00766.ARW
│
├── results/
│   └── experiment_results.json
│
├── src/
│   └── color_calibration_experiment.py
│
└── README.md
```

## Analysis Results
* **Conditioning drives solver selection:** Advancing from affine (degree-1) to cubic (degree-3) raises the raw condition number $\kappa_2(A)$ from `19.08` to `39,298.51` ($\kappa_2(A^TA) \approx 1.54 \times 10^9$). In the controlled stress test at $\kappa_2(A) \approx 1.18 \times 10^9$, Cholesky Normal Equations fail outright while CGS and MGS lose accuracy; Householder QR and SVD maintain orthogonality to machine precision ($\sim 10^{-15}$).
* **Stability does not replace regularization:** On 24 patches, unregularized degree-3 PCC achieves the lowest training RMSE (`0.00453`) but severely overfits ($\|M\|_F = 234.72$, LOOCV $\Delta E_{00} = 10.030$, Holdout $\Delta E_{00} = 20.057$). Applying **Truncated SVD** ($k=10$) reduces $\|M\|_F$ to `3.37` (LOOCV `4.904`, Holdout `3.636`), while **Ridge regression** ($\lambda = 10^{-3}$) reduces $\|M\|_F$ to `3.04` (LOOCV `4.519`, Holdout `2.399`).
* **Model parsimony matters:** At $\sigma = 0.01$, degree-2 PCC achieves the lowest overall LOOCV $\Delta E_{00}$ (`4.212`), while degree-1 affine achieves the lowest holdout $\Delta E_{00}$ (`2.106`). Under higher noise ($\sigma \ge 0.02$), affine regression outperforms all higher-order models.
* **Domain shift on analog scans:** Transferring a synthetically calibrated matrix directly onto a tone-mapped analog film scan introduces color casts and out-of-gamut clipping across all models, demonstrating that real-world visual stress testing remains essential alongside chart metrics.

## About
Author:
| Name | NIM |
|---|---|
| Christabelcyne Costan | 13525141 |
