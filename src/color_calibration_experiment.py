from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# 0. Canonical 24-Patch ColorChecker Reference (D65, 8-bit sRGB)
#    Published Macbeth/X-Rite ColorChecker Classic D65 sRGB table
#    (BabelColor technical data) Override with measured data via --csv
COLORCHECKER_NAMES: List[str] = [
    "Dark skin", "Light skin", "Blue sky", "Foliage", "Blue flower", "Bluish green",
    "Orange", "Purplish blue", "Moderate red", "Purple", "Yellow green", "Orange yellow",
    "Blue", "Green", "Red", "Yellow", "Magenta", "Cyan",
    "White 9.5", "Neutral 8", "Neutral 6.5", "Neutral 5", "Neutral 3.5", "Black 2",
]

COLORCHECKER_SRGB_8BIT = np.array([
    [115,  82,  68], [194, 150, 130], [ 98, 122, 157], [ 87, 108,  67], [133, 128, 177], [103, 189, 170],
    [214, 126,  44], [ 80,  91, 166], [193,  90,  99], [ 94,  60, 108], [157, 188,  64], [224, 163,  46],
    [ 56,  61, 150], [ 70, 148,  73], [175,  54,  60], [231, 199,  31], [187,  86, 149], [  8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [ 85,  85,  85], [ 52,  52,  52],
], dtype=np.float64)

EPS_MACH = np.finfo(np.float64).eps  # ~2.220446e-16

M_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)

D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# 1. Color-Space Conversions & CIEDE2000
def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Inverse IEC 61966-2-1 transfer function [Eq. 1]."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb_lin: np.ndarray) -> np.ndarray:
    """Forward IEC 61966-2-1 gamma encoding for display."""
    c = np.clip(np.asarray(rgb_lin, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def linear_srgb_to_xyz(rgb_lin: np.ndarray) -> np.ndarray:
    """Linear sRGB to CIE 1931 XYZ (D65) [Eq. 2]."""
    return np.asarray(rgb_lin, dtype=np.float64) @ M_SRGB_TO_XYZ.T


def xyz_to_lab(xyz: np.ndarray, white: np.ndarray = D65_WHITE) -> np.ndarray:
    """CIE XYZ to CIELAB (L*, a*, b*) [Eqs. 3-4]."""
    u = np.maximum(np.asarray(xyz, dtype=np.float64) / white, 0.0)
    delta = 6.0 / 29.0
    f = np.where(u > delta ** 3, np.cbrt(u), u / (3.0 * delta ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def linear_srgb_to_lab(rgb_lin: np.ndarray) -> np.ndarray:
    """Clamp to gamut [0, 1] and transform linear sRGB -> XYZ -> CIELAB."""
    return xyz_to_lab(linear_srgb_to_xyz(np.clip(rgb_lin, 0.0, 1.0)))


def ciede2000(lab1: np.ndarray, lab2: np.ndarray,
              kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> np.ndarray:
    """Vectorized ISO/CIE CIEDE2000 (Delta E_00) color difference [Eqs. 34-35]."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)

    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where((a1p == 0.0) & (b1 == 0.0), 0.0, h1p)
    h2p = np.where((a2p == 0.0) & (b2 == 0.0), 0.0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p

    prod_zero = (C1p * C2p) == 0.0
    dh_raw = h2p - h1p
    dhp = np.where(
        prod_zero, 0.0,
        np.where(np.abs(dh_raw) <= 180.0, dh_raw,
                 np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0))
    )
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)

    h_sum = h1p + h2p
    hp_bar = np.where(
        prod_zero, h_sum,
        np.where(np.abs(dh_raw) <= 180.0, 0.5 * h_sum,
                 np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)))
    )

    T = (1.0
         - 0.17 * np.cos(np.radians(hp_bar - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * hp_bar))
         + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0)))

    dtheta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lp_bar - 50.0) ** 2) / np.sqrt(20.0 + (Lp_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC

    termL = dLp / (kL * SL)
    termC = dCp / (kC * SC)
    termH = dHp / (kH * SH)
    return np.sqrt(np.maximum(termL ** 2 + termC ** 2 + termH ** 2 + RT * termC * termH, 0.0))


def verify_ciede2000() -> None:
    """Verify CIEDE2000 implementation against published Sharma et al. (2005) pairs."""
    pairs = [
        ([50.0000,  2.6772, -79.7751], [50.0000,  0.0000, -82.7485], 2.0425),
        ([50.0000,  3.1571, -77.2803], [50.0000,  0.0000, -82.7485], 2.8615),
        ([50.0000,  2.5000,   0.0000], [50.0000,  0.0000,  -2.5000], 4.3065),
        ([50.0000,  0.0000,   0.0000], [50.0000, -1.0000,   2.0000], 2.3669),
    ]
    for idx, (l1, l2, exp) in enumerate(pairs, 1):
        got = float(ciede2000(np.array(l1), np.array(l2)))
        assert abs(got - exp) < 1e-3, f"CIEDE2000 check {idx} failed: got {got:.4f}, exp {exp:.4f}"

# 2. Polynomial Feature Expansion
def polynomial_features(rgb: np.ndarray, degree: int, include_bias: bool = True) -> np.ndarray:
    """
    Build polynomial design matrix A^(d) for input shape (..., 3).
    Supports degree 1 (affine p=4 or linear p=3), 2 (p=10/9), 3 (p=20/19).
    """
    arr = np.asarray(rgb, dtype=np.float64)
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    cols: List[np.ndarray] = []

    if include_bias:
        cols.append(np.ones_like(R))
    cols.extend([R, G, B])
    if degree >= 2:
        cols.extend([R * R, G * G, B * B, R * G, R * B, G * B])
    if degree >= 3:
        cols.extend([
            R ** 3, G ** 3, B ** 3,
            (R * R) * G, (R * R) * B,
            (G * G) * R, (G * G) * B,
            (B * B) * R, (B * B) * G,
            R * G * B,
        ])
    if degree > 3:
        raise ValueError(f"Unsupported degree: {degree}")

    stacked = np.stack(cols, axis=-1)
    return stacked.reshape(-1, len(cols)) if arr.ndim > 2 else stacked


def apply_ccm(rgb_lin: np.ndarray, M: np.ndarray, degree: int, include_bias: bool = True) -> np.ndarray:
    """Apply polynomial CCM M in R^(p x 3) to an image or patch array (..., 3)."""
    orig_shape = rgb_lin.shape
    A = polynomial_features(rgb_lin.reshape(-1, 3), degree=degree, include_bias=include_bias)
    return (A @ M).reshape(orig_shape)


def column_equilibrate(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Column L2 equilibration A_s = A D^(-1) [Eq. 30]. Returns (A_s, d_vec)."""
    d = np.linalg.norm(A, axis=0)
    d = np.where(d == 0.0, 1.0, d)
    return A / d, d

# 3. Synthetic Camera Sensor Forward Model (Violating Luther-Ives condition)
def forward_synthetic_camera(rgb_lin: np.ndarray,
                             noise_std: float = 0.0,
                             rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Physically motivated non-ideal camera response model:
      - Unbalanced Bayer spectral sensitivity (green-heavy, cross-channel bleed)
      - Mild channel nonlinearity + inter-channel saturation cross-talk
      - Subtle optical flare / black-level offset
      - Optional additive Gaussian sensor noise (shot + read proxy)
    """
    c = np.clip(np.asarray(rgb_lin, dtype=np.float64), 0.0, 1.0)
    orig_shape = c.shape
    x = c.reshape(-1, 3)

    S_cam = np.array([
        [0.68, 0.20, 0.07],
        [0.14, 0.86, 0.14],
        [0.05, 0.22, 0.66],
    ], dtype=np.float64)

    y = x @ S_cam.T
    R, G, B = y[:, 0], y[:, 1], y[:, 2]
    R_nl = 0.86 * (R ** 0.92) + 0.14 * (R * G) - 0.07 * (R * R) + 0.012
    G_nl = 0.88 * (G ** 0.94) - 0.10 * (G * B) + 0.06 * (R * G) + 0.015
    B_nl = 0.85 * (B ** 0.90) + 0.13 * (B * G) - 0.08 * (B * B) + 0.010

    R_nl += 0.06 * (R ** 3) - 0.04 * (R * B * B)
    B_nl += 0.05 * (B ** 3) - 0.03 * (R * R * B)

    out = np.stack([R_nl, G_nl, B_nl], axis=-1)
    if noise_std > 0.0 and rng is not None:
        out = out + rng.normal(0.0, noise_std, size=out.shape)
    return np.clip(out, 0.0, 1.0).reshape(orig_shape)

# 4. From-Scratch Alin Solvers
def back_substitution(R: np.ndarray, C: np.ndarray, eps_tol: float = 1e-12) -> np.ndarray:
    """Solve upper-triangular system R X = C via backward substitution [Eq. 31]."""
    p = R.shape[0]
    X = np.zeros((p, C.shape[1]), dtype=np.float64)
    for i in range(p - 1, -1, -1):
        diag = R[i, i]
        if abs(diag) <= eps_tol:
            raise np.linalg.LinAlgError(f"Zero/tiny diagonal R[{i},{i}] = {diag:.3e}")
        X[i, :] = (C[i, :] - R[i, i + 1:] @ X[i + 1:, :]) / diag
    return X


def forward_substitution(L: np.ndarray, C: np.ndarray, eps_tol: float = 1e-12) -> np.ndarray:
    """Solve lower-triangular system L X = C via forward substitution."""
    p = L.shape[0]
    X = np.zeros((p, C.shape[1]), dtype=np.float64)
    for i in range(p):
        diag = L[i, i]
        if abs(diag) <= eps_tol:
            raise np.linalg.LinAlgError(f"Zero/tiny diagonal L[{i},{i}] = {diag:.3e}")
        X[i, :] = (C[i, :] - L[i, :i] @ X[:i, :]) / diag
    return X


def cholesky_from_scratch(G: np.ndarray) -> np.ndarray:
    """Compute lower-triangular Cholesky factor L such that G = L L^T."""
    p = G.shape[0]
    L = np.zeros((p, p), dtype=np.float64)
    for i in range(p):
        for j in range(i + 1):
            s = G[i, j] - np.dot(L[i, :j], L[j, :j])
            if i == j:
                if s <= 0.0:
                    raise np.linalg.LinAlgError(f"Gram matrix not SPD at pivot {i} (s={s:.3e})")
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


def solve_normal_equations(A: np.ndarray, B: np.ndarray, equilibrate: bool = True) -> Dict:
    """Solve (A^T A) M = A^T B via Cholesky factorization [Eq. 10]."""
    A_s, d = column_equilibrate(A) if equilibrate else (A.copy(), np.ones(A.shape[1]))
    G = A_s.T @ A_s
    rhs = A_s.T @ B
    L = cholesky_from_scratch(G)
    Y = forward_substitution(L, rhs, eps_tol=1e-15)
    M_tilde = back_substitution(L.T, Y, eps_tol=1e-15)
    M = M_tilde / d[:, None]
    return {
        "M": M,
        "eps_orth": np.nan,
        "eps_fac": float(np.linalg.norm(G - L @ L.T, "fro") / max(np.linalg.norm(G, "fro"), 1e-30)),
        "r_eff": float(A.shape[1]),
    }


def cgs_qr(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Classical Gram-Schmidt thin QR factorization."""
    N, p = A.shape
    Q = np.zeros((N, p), dtype=np.float64)
    R = np.zeros((p, p), dtype=np.float64)
    for k in range(p):
        a_k = A[:, k]
        v = a_k.copy()
        for j in range(k):
            R[j, k] = np.dot(Q[:, j], a_k)
            v = v - R[j, k] * Q[:, j]
        R[k, k] = np.linalg.norm(v)
        if R[k, k] <= 1e-15:
            raise np.linalg.LinAlgError(f"CGS rank loss at column {k}")
        Q[:, k] = v / R[k, k]
    return Q, R


def mgs_qr(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Modified Gram-Schmidt thin QR factorization [Eq. 16]."""
    N, p = A.shape
    V = A.astype(np.float64).copy()
    Q = np.zeros((N, p), dtype=np.float64)
    R = np.zeros((p, p), dtype=np.float64)
    for k in range(p):
        R[k, k] = np.linalg.norm(V[:, k])
        if R[k, k] <= 1e-15:
            raise np.linalg.LinAlgError(f"MGS rank loss at column {k}")
        Q[:, k] = V[:, k] / R[k, k]
        for j in range(k + 1, p):
            R[k, j] = np.dot(Q[:, k], V[:, j])
            V[:, j] = V[:, j] - R[k, j] * Q[:, k]
    return Q, R


def solve_qr_gs(A: np.ndarray, B: np.ndarray, modified: bool = True,
                equilibrate: bool = True) -> Dict:
    """Solve least squares via CGS or MGS QR + back substitution."""
    A_s, d = column_equilibrate(A) if equilibrate else (A.copy(), np.ones(A.shape[1]))
    Q1, R1 = mgs_qr(A_s) if modified else cgs_qr(A_s)
    M_tilde = back_substitution(R1, Q1.T @ B, eps_tol=1e-14)
    M = M_tilde / d[:, None]
    p = A_s.shape[1]
    return {
        "M": M,
        "Q1": Q1,
        "R1": R1,
        "eps_orth": float(np.linalg.norm(Q1.T @ Q1 - np.eye(p), "fro")),
        "eps_fac": float(np.linalg.norm(A_s - Q1 @ R1, "fro") / max(np.linalg.norm(A_s, "fro"), 1e-30)),
        "r_eff": float(p),
    }


def solve_householder_qr(A: np.ndarray, B: np.ndarray, eps_tol: float = 1e-12,
                         equilibrate: bool = True, form_Q: bool = False) -> Dict:
    """Algorithm 1: Polynomial CCM Estimation via Householder QR (implicit Q)."""
    A_s, d = column_equilibrate(A) if equilibrate else (A.copy(), np.ones(A.shape[1]))
    N, p = A_s.shape
    R = A_s.copy()
    C = B.astype(np.float64).copy()
    reflectors: List[Optional[np.ndarray]] = []

    for k in range(p):
        x = R[k:N, k]
        norm_x = np.linalg.norm(x)
        if np.linalg.norm(x[1:]) <= eps_tol * max(norm_x, 1e-30):
            reflectors.append(None)
            continue
        s = 1.0 if x[0] >= 0.0 else -1.0
        u = x.copy()
        u[0] += s * norm_x
        v = u / np.linalg.norm(u)
        reflectors.append(v)

        R[k:N, k:p] -= 2.0 * np.outer(v, v @ R[k:N, k:p])
        R[k + 1:N, k] = 0.0
        C[k:N, :] -= 2.0 * np.outer(v, v @ C[k:N, :])

    R1 = R[:p, :p]
    C1 = C[:p, :]
    M_tilde = back_substitution(R1, C1, eps_tol=eps_tol)
    M = M_tilde / d[:, None]

    out = {"M": M, "R1": R1, "r_eff": float(p), "eps_orth": np.nan, "eps_fac": np.nan}
    if form_Q:
        Q1 = np.zeros((N, p), dtype=np.float64)
        Q1[:p, :p] = np.eye(p)
        for k in range(p - 1, -1, -1):
            v = reflectors[k]
            if v is not None:
                Q1[k:N, :] -= 2.0 * np.outer(v, v @ Q1[k:N, :])
        out["Q1"] = Q1
        out["eps_orth"] = float(np.linalg.norm(Q1.T @ Q1 - np.eye(p), "fro"))
        out["eps_fac"] = float(np.linalg.norm(A_s - Q1 @ R1, "fro") / max(np.linalg.norm(A_s, "fro"), 1e-30))
    return out


def solve_svd(A: np.ndarray, B: np.ndarray, mode: str = "MP",
              tau: float = 0.0, rank_k: Optional[int] = None,
              lam: float = 0.0, equilibrate: bool = True) -> Dict:
    """Algorithm 2: Polynomial CCM Estimation via thin SVD / TSVD / Ridge."""
    A_s, d = column_equilibrate(A) if equilibrate else (A.copy(), np.ones(A.shape[1]))
    N, p = A_s.shape
    U1, sigma, Vt = np.linalg.svd(A_s, full_matrices=False)
    V = Vt.T
    W = U1.T @ B
    M_tilde = np.zeros((p, B.shape[1]), dtype=np.float64)
    r_eff = 0.0

    for i in range(p):
        si = sigma[i]
        if mode == "MP":
            tol = max(N, p) * EPS_MACH * sigma[0]
            if si > tol:
                w_i = 1.0 / si
                r_eff += 1.0
            else:
                w_i = 0.0
        elif mode == "TSVD":
            keep = (i < rank_k) if rank_k is not None else (si >= tau)
            if keep and si > 0.0:
                w_i = 1.0 / si
                r_eff += 1.0
            else:
                w_i = 0.0
        elif mode == "RIDGE":
            w_i = si / (si * si + lam)
            r_eff += (si * si) / (si * si + lam)
        else:
            raise ValueError(f"Unknown SVD mode: {mode}")
        if w_i != 0.0:
            M_tilde += w_i * np.outer(V[:, i], W[i, :])

    M = M_tilde / d[:, None]
    eps_orth_u = float(np.linalg.norm(U1.T @ U1 - np.eye(p), "fro"))
    eps_orth_v = float(np.linalg.norm(V.T @ V - np.eye(p), "fro"))
    eps_fac = float(np.linalg.norm(A_s - (U1 * sigma) @ Vt, "fro") / max(np.linalg.norm(A_s, "fro"), 1e-30))
    return {
        "M": M,
        "sigma": sigma,
        "r_eff": float(r_eff),
        "eps_orth": max(eps_orth_u, eps_orth_v),
        "eps_fac": eps_fac,
    }


# 5. Metrics & Leave-One-Out Cross-Validation
def compute_error_metrics(pred_lin: np.ndarray, ref_lin: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, relative residual, out-of-gamut %, and CIEDE2000 stats."""
    diff = pred_lin - ref_lin
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    eta_rel = float(np.linalg.norm(diff, "fro") / max(np.linalg.norm(ref_lin, "fro"), 1e-30))
    oog_neg = float(np.mean(pred_lin < 0.0) * 100.0)
    oog_pos = float(np.mean(pred_lin > 1.0) * 100.0)
    oog_frac = float(np.mean((pred_lin < 0.0) | (pred_lin > 1.0)) * 100.0)
    de00 = ciede2000(linear_srgb_to_lab(pred_lin), linear_srgb_to_lab(ref_lin))
    return {
        "rmse": rmse,
        "mae": mae,
        "eta_rel": eta_rel,
        "oog_neg_pct": oog_neg,
        "oog_pos_pct": oog_pos,
        "oog_pct": oog_frac,
        "de00_mean": float(np.mean(de00)),
        "de00_median": float(np.median(de00)),
        "de00_p95": float(np.percentile(de00, 95)),
        "de00_max": float(np.max(de00)),
    }


def loocv_eval(cam_rgb: np.ndarray, ref_lin: np.ndarray, degree: int,
               solver_fn) -> Dict[str, float]:
    """Leave-One-Out Cross-Validation across all N patches [Eq. 37]."""
    N = cam_rgb.shape[0]
    A_all = polynomial_features(cam_rgb, degree=degree, include_bias=True)
    preds = np.zeros_like(ref_lin)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        res = solver_fn(A_all[mask], ref_lin[mask])
        preds[i] = A_all[i:i + 1] @ res["M"]
    return compute_error_metrics(preds, ref_lin)

# 6. Data Loading (Synthetic or External CSV, .ARW/Preview Loader)
def load_dataset_csv(path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Optional external ColorChecker CSV loader.
    Expected columns: name (optional), cam_R, cam_G, cam_B, ref_R, ref_G, ref_B
    (linearized in [0, 1]).
    """
    cam, ref, names = [], [], []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, 1):
            names.append(row.get("name", f"Patch_{idx}"))
            cam.append([float(row["cam_R"]), float(row["cam_G"]), float(row["cam_B"])])
            ref.append([float(row["ref_R"]), float(row["ref_G"]), float(row["ref_B"])])
    return np.array(cam, dtype=np.float64), np.array(ref, dtype=np.float64), names


def _has_rawpy() -> bool:
    try:
        import rawpy
        return True
    except ImportError:
        return False


def load_image_linear(path: str, raw_fallback_preview: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Load an image into linear float64 [0, 1] RGB. Uses rawpy for RAW files if installed."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".arw", ".cr2", ".cr3", ".nef", ".dng", ".raf"} and os.path.exists(path):
        try:
            import rawpy  # type: ignore
            with rawpy.imread(path) as raw:
                rgb16 = raw.postprocess(
                    gamma=(1, 1),
                    no_auto_bright=True,
                    output_bps=16,
                    use_camera_wb=False,
                    output_color=rawpy.ColorSpace.raw,
                )
            arr = np.clip(rgb16.astype(np.float64) / 65535.0, 0.0, 1.0)
            return arr, f"Linear RAW ({os.path.basename(path)})"
        except ImportError:
            print(f"[INFO] 'rawpy' not installed; using preview fallback for {path}.")
            if raw_fallback_preview and os.path.exists(raw_fallback_preview):
                path = raw_fallback_preview
            else:
                raise
    im = Image.open(path).convert("RGB")
    arr_srgb = np.asarray(im, dtype=np.float64) / 255.0
    return srgb_to_linear(arr_srgb), f"Approx. linearized ({os.path.basename(path)})"

# 7. Experiment Runner & Figure Generation
def benchmark_runtime(fn, reps: int = 150) -> float:
    """Median single-call runtime in milliseconds."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def _style_ieee() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 200,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _crop_frac(img: np.ndarray, box_frac: Tuple[float, float, float, float]) -> np.ndarray:
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(box_frac[0] * W), int(box_frac[1] * H), int(box_frac[2] * W), int(box_frac[3] * H)
    return img[y0:y1, x0:x1]


def generate_fig2_pipeline(out_path: str) -> None:
    _style_ieee()
    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    steps = [
        (0.12, 1.05, 1.44, 1.28, "#1E293B", "1. Input & Linearize\nColorChecker ($N=24$)\nRAW / Inv. Gamma\n[Eq. 1]"),
        (1.78, 1.05, 1.44, 1.28, "#0F4C81", "2. ROI Filtering\n50–60% center crop\nClip/floor discard\nMedian RGB $\\mathbf{c}_i$"),
        (3.44, 1.05, 1.48, 1.28, "#0E7490", "3. Design Matrix\nPolynomial $\\phi_d(\\mathbf{c})$\n$d \\in \\{1, 2, 3\\}$\nScale $A_s = A D^{-1}$"),
        (5.14, 1.05, 1.62, 1.28, "#1D4ED8", "4. Solver Stage\nNormal Eq. | CGS/MGS\nHouseholder QR (Alg. 1)\nSVD/TSVD/Ridge (Alg. 2)"),
        (6.98, 1.05, 1.32, 1.28, "#334155", "5. Unscale CCM\n$M = D^{-1}\\tilde{M}$\n$M \\in \\mathbb{R}^{p \\times 3}$\n[Eq. 30]"),
        (8.52, 1.05, 1.36, 1.28, "#7C2D12", "6. Evaluation\nRMSE, $\\Delta E_{00}$,\nLOOCV, $\\kappa_2$,\nVisual Transfer"),
    ]
    for x, y, w, h, color, text in steps:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
                             facecolor=color, edgecolor="white", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color="white", fontsize=7.4, fontweight="bold", linespacing=1.4)

    for i in range(len(steps) - 1):
        x0 = steps[i][0] + steps[i][2] + 0.03
        x1 = steps[i + 1][0] - 0.03
        arr = FancyArrowPatch((x0, 1.69), (x1, 1.69), arrowstyle="-|>", mutation_scale=12,
                              color="#475569", linewidth=1.5)
        ax.add_patch(arr)

    ax.text(5.0, 2.72, "End-to-End Camera Color Calibration & Polynomial CCM Estimation Pipeline",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")

    ax.add_patch(FancyBboxPatch((0.95, 0.20), 3.80, 0.56, boxstyle="round,pad=0.03,rounding_size=0.08",
                                facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0))
    ax.text(2.85, 0.48, "Quantitative Track: Synthetic Sensor + ColorChecker Reference\nMetrics: $\\kappa_2(A)$, $\\varepsilon_{\\mathrm{orth}}$, RMSE, $\\Delta E_{00}$, LOOCV",
            ha="center", va="center", fontsize=7.1, color="#1E293B", linespacing=1.4)

    ax.add_patch(FancyBboxPatch((5.25, 0.20), 3.80, 0.56, boxstyle="round,pad=0.03,rounding_size=0.08",
                                facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.0))
    ax.text(7.15, 0.48, "Qualitative Track: Visual Transfer & Noise Stress-Test\nDaylight Capture (Fig. 1) + Analog Devscan JPEG (Fig. 5)",
            ha="center", va="center", fontsize=7.1, color="#7F1D1D", linespacing=1.4)

    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig3_spectra(spectra_scaled: Dict[int, np.ndarray],
                          spectra_raw: Dict[int, np.ndarray],
                          out_path: str) -> None:
    _style_ieee()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.45))
    colors = {1: "#0F766E", 2: "#2563EB", 3: "#DC2626"}
    markers = {1: "o", 2: "s", 3: "^"}
    labels = {1: "Deg-1 Affine ($p=4$)", 2: "Deg-2 Quadratic ($p=10$)", 3: "Deg-3 Cubic ($p=20$)"}

    for ax, spec_dict, title in [
        (axes[0], spectra_raw, "(a) Raw Design Matrix $A^{(d)}$ (Unscaled)"),
        (axes[1], spectra_scaled, "(b) Column-Equilibrated $A_s = A^{(d)} D^{-1}$"),
    ]:
        for d in [1, 2, 3]:
            sig = spec_dict[d]
            idx = np.arange(1, len(sig) + 1)
            kap = sig[0] / sig[-1]
            ax.semilogy(idx, sig, marker=markers[d], color=colors[d], linewidth=1.6,
                        markersize=4.8, label=f"{labels[d]}  ($\\kappa_2={kap:.1e}$)")
        ax.set_title(title, pad=8)
        ax.set_xlabel("Singular Value Index $i$")
        ax.set_ylabel("Singular Value $\\sigma_i$ (log scale)")
        ax.set_xticks(np.arange(0, 22, 2))
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig4_tradeoff(tsvd_sweep: List[Dict], ridge_sweep: List[Dict],
                           noise_rows: List[Dict], best_k: int, best_lam: float,
                           out_path: str) -> None:
    _style_ieee()
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.6))

    ks = [r["k"] for r in tsvd_sweep]
    axes[0].plot(ks, [r["train_de00"] for r in tsvd_sweep], "o-", color="#0F766E", label="Train $\\Delta E_{00}$")
    axes[0].plot(ks, [r["loocv_de00"] for r in tsvd_sweep], "s-", color="#DC2626", label="LOOCV $\\Delta E_{00}$")
    axes[0].plot(ks, [r["holdout_de00"] for r in tsvd_sweep], "^--", color="#2563EB", label="Holdout (216 colors)")
    axes[0].axvline(best_k, color="#64748B", linestyle=":", linewidth=1.3, label=f"Best LOOCV $k={best_k}$")
    axes[0].set_title("(a) TSVD Rank Truncation (Deg-3)", pad=7)
    axes[0].set_xlabel("Retained Rank $k$ (of $p=20$)")
    axes[0].set_ylabel("Mean CIEDE2000 ($\\Delta E_{00}$)")
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0, 32)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper center", ncol=2, frameon=True, facecolor="white",
                   framealpha=0.95, fontsize=6.4)

    rz = [r for r in ridge_sweep if r["lambda"] > 0]
    lams = [r["lambda"] for r in rz]
    axes[1].semilogx(lams, [r["train_de00"] for r in rz], "o-", color="#0F766E", label="Train $\\Delta E_{00}$")
    axes[1].semilogx(lams, [r["loocv_de00"] for r in rz], "s-", color="#DC2626", label="LOOCV $\\Delta E_{00}$")
    axes[1].semilogx(lams, [r["holdout_de00"] for r in rz], "^--", color="#2563EB", label="Holdout (216 colors)")
    axes[1].axvline(best_lam, color="#64748B", linestyle=":", linewidth=1.3, label=f"Best $\\lambda={best_lam:.0e}$")
    axes[1].set_title("(b) Tikhonov / Ridge Damping (Deg-3)", pad=7)
    axes[1].set_xlabel("Regularization Parameter $\\lambda$ (log)")
    axes[1].set_ylabel("Mean CIEDE2000 ($\\Delta E_{00}$)")
    axes[1].set_ylim(0, 26)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.35)
    axes[1].legend(loc="upper center", ncol=2, frameon=True, facecolor="white",
                   framealpha=0.95, fontsize=6.4)

    palette = {
        "Deg-1 Affine (QR)":             ("#475569", "d--"),
        "Deg-2 PCC (QR)":                ("#2563EB", "s-"),
        "Deg-3 PCC (MP/QR)":             ("#DC2626", "^-"),
        f"Deg-3 TSVD (k={best_k})":      ("#0F766E", "o-"),
        f"Deg-3 Ridge ({best_lam:.0e})": ("#9333EA", "v-."),
    }
    for mname, (col, style) in palette.items():
        sub = [r for r in noise_rows if r["model"] == mname]
        if not sub:
            continue
        axes[2].plot([r["sigma_noise"] for r in sub], [r["loocv_de00"] for r in sub],
                     style, color=col, linewidth=1.5, markersize=4.5, label=mname)
    axes[2].set_title("(c) Noise Robustness (LOOCV)", pad=7)
    axes[2].set_xlabel("Additive Sensor Noise $\\sigma_{\\mathrm{noise}}$")
    axes[2].set_ylabel("Mean LOOCV $\\Delta E_{00}$")
    axes[2].set_ylim(0, 25)
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(loc="upper left", frameon=True, facecolor="white",
                   framealpha=0.95, fontsize=6.6)

    plt.tight_layout(w_pad=1.8)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig6_colorchecker(ref_lin: np.ndarray, cam_lin: np.ndarray,
                               models: Dict[str, Tuple[np.ndarray, int]],
                               best_k: int, out_path: str) -> None:
    """Visual split-patch comparison across 24 ColorChecker patches."""
    _style_ieee()
    pred_d1 = np.clip(apply_ccm(cam_lin, *models["deg1"]), 0.0, 1.0)
    pred_d2 = np.clip(apply_ccm(cam_lin, *models["deg2_qr"]), 0.0, 1.0)
    pred_ts = np.clip(apply_ccm(cam_lin, *models["deg3_tsvd"]), 0.0, 1.0)

    panels = [
        ("Uncalibrated\nCamera", linear_to_srgb(cam_lin),
         ciede2000(linear_srgb_to_lab(cam_lin), linear_srgb_to_lab(ref_lin)).mean()),
        ("Deg-1 Affine\n(Householder QR)", linear_to_srgb(pred_d1),
         ciede2000(linear_srgb_to_lab(pred_d1), linear_srgb_to_lab(ref_lin)).mean()),
        ("Deg-2 PCC\n(Householder QR)", linear_to_srgb(pred_d2),
         ciede2000(linear_srgb_to_lab(pred_d2), linear_srgb_to_lab(ref_lin)).mean()),
        (f"Deg-3 PCC\n(TSVD $k={best_k}$)", linear_to_srgb(pred_ts),
         ciede2000(linear_srgb_to_lab(pred_ts), linear_srgb_to_lab(ref_lin)).mean()),
    ]
    ref_srgb = linear_to_srgb(ref_lin)

    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.05))
    for ax, (title, p_srgb, mean_de) in zip(axes, panels):
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 4)
        ax.set_aspect("equal")
        ax.axis("off")
        for idx in range(24):
            row = 3 - (idx // 6)
            col = idx % 6
            ax.add_patch(mpatches.Rectangle((col + 0.05, row + 0.05), 0.45, 0.90,
                                            facecolor=ref_srgb[idx], edgecolor="none"))
            ax.add_patch(mpatches.Rectangle((col + 0.50, row + 0.05), 0.45, 0.90,
                                            facecolor=p_srgb[idx], edgecolor="none"))
            ax.add_patch(mpatches.Rectangle((col + 0.05, row + 0.05), 0.90, 0.90,
                                            fill=False, edgecolor="#1E293B", linewidth=0.5))
        ax.set_title(f"{title}\n(train $\\Delta E_{{00}} = {mean_de:.2f}$)", fontsize=8.4, pad=6)

    fig.suptitle("ColorChecker 24-Patch Reconstruction  (Left half: Reference D65  |  Right half: Output)",
                 fontsize=9.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()


def generate_fig1_visual_comparison(src_path: str, preview_path: Optional[str],
                                    models: Dict[str, Tuple[np.ndarray, int]],
                                    best_k: int, out_path: str,
                                    simulate_uncalibrated: bool = True,
                                    noise_std: float = 0.01,
                                    rng: Optional[np.random.Generator] = None) -> Dict:
    """Fig. 1: Visual Before/After comparison anchoring Page 1."""
    _style_ieee()
    lin_img, src_label = load_image_linear(src_path, raw_fallback_preview=preview_path)
    lin_crop = _crop_frac(lin_img, (0.08, 0.02, 0.72, 0.88))

    if simulate_uncalibrated:
        cam_img = forward_synthetic_camera(lin_crop, noise_std=noise_std, rng=rng)
        before_title = "Simulated Uncalibrated Sensor\n(Bayer bias + cross-talk)"
        ref_for_err = lin_crop
        ref_lab_sub = linear_srgb_to_lab(ref_for_err[::4, ::4])
        mid_mask = ref_lab_sub[..., 0] >= 20.0
    else:
        cam_img = lin_crop
        before_title = f"Raw Linear Input\n({os.path.basename(src_path)})"
        ref_for_err = None
        ref_lab_sub = None
        mid_mask = None

    p_d1 = np.clip(apply_ccm(cam_img, *models["deg1"]), 0.0, 1.0)
    p_d2 = np.clip(apply_ccm(cam_img, *models["deg2_qr"]), 0.0, 1.0)
    p_d3_tsvd = np.clip(apply_ccm(cam_img, *models["deg3_tsvd"]), 0.0, 1.0)

    panels = [
        (before_title, cam_img),
        ("Deg-1 Affine (QR)", p_d1),
        ("Deg-2 PCC (Householder QR)", p_d2),
        (f"Deg-3 PCC (TSVD $k={best_k}$)", p_d3_tsvd),
    ]

    stats: Dict = {"source_label": src_label, "simulated_sensor": simulate_uncalibrated}
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.05))
    for ax, (title, arr_lin) in zip(axes, panels):
        ax.imshow(linear_to_srgb(arr_lin))
        ax.axis("off")
        if ref_for_err is not None and ref_lab_sub is not None and mid_mask is not None:
            sub_lab = linear_srgb_to_lab(arr_lin[::4, ::4])
            de_map = ciede2000(sub_lab, ref_lab_sub)
            de_mean = float(de_map.mean())
            de_mid = float(de_map[mid_mask].mean())
            rmse = float(np.sqrt(np.mean((arr_lin - ref_for_err) ** 2)))
            ax.set_title(f"{title}\nRMSE={rmse:.4f} | Mid $\\Delta E_{{00}}$={de_mid:.2f}",
                         fontsize=7.8, pad=5)
            stats[title.replace("\n", " ")] = {
                "rmse": rmse, "de00_all": de_mean, "de00_midtone_L20plus": de_mid
            }
        else:
            ax.set_title(title, fontsize=8.0, pad=5)

    plt.tight_layout(w_pad=0.6)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()
    return stats

def generate_fig5_analog_stresstest(analog_path: str,
                                    models: Dict[str, Tuple[np.ndarray, int]],
                                    best_k: int, out_path: str,
                                    analog_label: Optional[str] = None) -> Dict:
    """
    Fig. 5: Qualitative Stress-Test on Mixed-Lighting Analog Devscan JPEG.
    Smooth flat wall box (x=0.005..0.085, y=0.08..0.44) sits strictly left of
    the dark doorframe edge to measure pure film-grain / sensor-noise energy.
    """
    _style_ieee()
    lin_img, _ = load_image_linear(analog_path)
    roi = _crop_frac(lin_img, (0.20, 0.25, 0.85, 0.90))
    wall_box = (0.005, 0.08, 0.085, 0.44)

    raw_d1 = apply_ccm(roi, *models["deg1"])
    raw_d2 = apply_ccm(roi, *models["deg2_qr"])
    raw_d3_mp = apply_ccm(roi, *models["deg3_mp"])
    raw_d3_tsvd = apply_ccm(roi, *models["deg3_tsvd"])

    def wall_grain_lap_std(img_lin: np.ndarray) -> float:
        wall = _crop_frac(np.clip(img_lin, 0.0, 1.0), wall_box)
        gray = 0.2126 * wall[..., 0] + 0.7152 * wall[..., 1] + 0.0722 * wall[..., 2]
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1] + gray[2:, 1:-1]
            + gray[1:-1, :-2] + gray[1:-1, 2:]
        )
        return float(np.std(lap))

    def clip_stats(img_raw: np.ndarray) -> Tuple[float, float, float]:
        neg = float(np.mean(img_raw < 0.0) * 100.0)
        pos = float(np.mean(img_raw > 1.0) * 100.0)
        tot = float(np.mean((img_raw < 0.0) | (img_raw > 1.0)) * 100.0)
        return neg, pos, tot

    panels = [
        ("Analog Scan Input\n(Approx. Linearized)", roi, roi),
        ("Deg-1 Affine (QR)", raw_d1, np.clip(raw_d1, 0.0, 1.0)),
        ("Deg-2 PCC (QR)", raw_d2, np.clip(raw_d2, 0.0, 1.0)),
        ("Deg-3 PCC Unreg. (MP)", raw_d3_mp, np.clip(raw_d3_mp, 0.0, 1.0)),
        (f"Deg-3 PCC (TSVD $k={best_k}$)", raw_d3_tsvd, np.clip(raw_d3_tsvd, 0.0, 1.0)),
    ]

    stats: Dict = {}
    fig, axes = plt.subplots(2, 5, figsize=(11.3, 4.9),
                             gridspec_kw={"height_ratios": [1.55, 1.0]})
    for col, (title, arr_raw, arr_clip) in enumerate(panels):
        srgb_full = linear_to_srgb(arr_clip)
        axes[0, col].imshow(srgb_full)
        axes[0, col].axis("off")
        lap_s = wall_grain_lap_std(arr_clip)
        neg_p, pos_p, tot_p = clip_stats(arr_raw)
        axes[0, col].set_title(f"{title}\nOOG={tot_p:.1f}% (Hi={pos_p:.1f}%) | Grain $\\sigma$={lap_s:.4f}",
                               fontsize=7.0, pad=5)
        H, W = srgb_full.shape[:2]
        x0, y0, x1, y1 = wall_box
        rect = mpatches.Rectangle((int(x0 * W), int(y0 * H)),
                                  int((x1 - x0) * W), int((y1 - y0) * H),
                                  fill=False, edgecolor="#FACC15", linewidth=1.3, linestyle="--")
        axes[0, col].add_patch(rect)

        wall_zoom = _crop_frac(srgb_full, wall_box)
        axes[1, col].imshow(wall_zoom, aspect="auto")
        axes[1, col].axis("off")
        axes[1, col].set_title("Flat wall-grain zoom", fontsize=6.9, pad=3, color="#334155")

        stats[title.replace("\n", " ")] = {
            "oog_neg_pct": neg_p, "oog_pos_pct": pos_p, "oog_total_pct": tot_p,
            "wall_laplacian_std": lap_s,
        }

    lbl = analog_label or os.path.basename(analog_path)
    fig.suptitle(f"Stress-Test Transfer on Mixed-Lighting Analog Devscan ({lbl}): Unregularized Deg-3 vs. TSVD",
                 fontsize=9.2, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.945], w_pad=0.55, h_pad=0.55)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close()
    return stats


def run_all_experiments(args) -> Dict:
    verify_ciede2000()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.csv and os.path.exists(args.csv):
        cam_noisy, ref_lin, patch_names = load_dataset_csv(args.csv)
        data_source = f"External CSV ({os.path.basename(args.csv)})"
    else:
        ref_lin = srgb_to_linear(COLORCHECKER_SRGB_8BIT / 255.0)
        cam_noisy = forward_synthetic_camera(ref_lin, noise_std=args.noise, rng=rng)
        patch_names = COLORCHECKER_NAMES
        data_source = f"Synthetic camera model (N={len(ref_lin)}, sigma_noise={args.noise}, seed={args.seed})"

    grid_vals = np.linspace(0.08, 0.92, 6)
    rr, gg, bb = np.meshgrid(grid_vals, grid_vals, grid_vals, indexing="ij")
    holdout_ref_lin = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    holdout_cam_lin = forward_synthetic_camera(holdout_ref_lin, noise_std=0.0)

    results: Dict = {"metadata": {"source": data_source, "noise_std": args.noise, "seed": args.seed}}

    A2_chk = polynomial_features(cam_noisy, degree=2, include_bias=True)
    A2_s, d2 = column_equilibrate(A2_chk)
    M_lstsq = np.linalg.lstsq(A2_s, ref_lin, rcond=None)[0] / d2[:, None]
    M_hh = solve_householder_qr(A2_chk, ref_lin, form_Q=True)["M"]
    M_mgs = solve_qr_gs(A2_chk, ref_lin, modified=True)["M"]
    M_svd = solve_svd(A2_chk, ref_lin, mode="MP")["M"]
    Q_np, R_np = np.linalg.qr(A2_s, mode="reduced")
    M_npqr = np.linalg.solve(R_np, Q_np.T @ ref_lin) / d2[:, None]
    results["cross_verification_deg2_max_abs_diff"] = {
        "householder_vs_lstsq": float(np.max(np.abs(M_hh - M_lstsq))),
        "householder_vs_npqr": float(np.max(np.abs(M_hh - M_npqr))),
        "mgs_vs_lstsq": float(np.max(np.abs(M_mgs - M_lstsq))),
        "svd_mp_vs_lstsq": float(np.max(np.abs(M_svd - M_lstsq))),
    }

    table2 = []
    spectra: Dict[int, np.ndarray] = {}
    spectra_raw: Dict[int, np.ndarray] = {}
    for d in [1, 2, 3]:
        A = polynomial_features(cam_noisy, degree=d, include_bias=True)
        A_s, _ = column_equilibrate(A)
        sig_raw = np.linalg.svd(A, compute_uv=False)
        sig_s = np.linalg.svd(A_s, compute_uv=False)
        spectra_raw[d] = sig_raw
        spectra[d] = sig_s
        k_raw = float(sig_raw[0] / sig_raw[-1])
        k_s = float(sig_s[0] / sig_s[-1])
        table2.append({
            "degree": d, "p": int(A.shape[1]), "dof": int(A.shape[0] - A.shape[1]),
            "sigma_max_raw": float(sig_raw[0]), "sigma_min_raw": float(sig_raw[-1]),
            "kappa_raw": k_raw, "kappa_raw_sq": k_raw ** 2,
            "sigma_max_scaled": float(sig_s[0]), "sigma_min_scaled": float(sig_s[-1]),
            "kappa_scaled": k_s, "kappa_scaled_sq": k_s ** 2,
        })
    results["table2_conditioning"] = table2

    A3 = polynomial_features(cam_noisy, degree=3, include_bias=True)
    tsvd_sweep = []
    for k in [4, 6, 8, 10, 12, 14, 16, 18, 19, 20]:
        fn_k = lambda a, b, kk=k: solve_svd(a, b, mode="TSVD", rank_k=kk)
        res_k = fn_k(A3, ref_lin)
        tr_k = compute_error_metrics(A3 @ res_k["M"], ref_lin)
        lo_k = loocv_eval(cam_noisy, ref_lin, 3, fn_k)
        ho_k = compute_error_metrics(apply_ccm(holdout_cam_lin, res_k["M"], 3), holdout_ref_lin)
        tsvd_sweep.append({
            "k": k, "tau_approx": float(res_k["sigma"][k - 1]),
            "kappa_eff": float(res_k["sigma"][0] / res_k["sigma"][k - 1]),
            "M_fro": float(np.linalg.norm(res_k["M"], "fro")),
            "train_de00": tr_k["de00_mean"], "loocv_de00": lo_k["de00_mean"],
            "holdout_de00": ho_k["de00_mean"],
            "train_rmse": tr_k["rmse"], "loocv_rmse": lo_k["rmse"],
        })
    best_k = min(tsvd_sweep, key=lambda r: r["loocv_de00"])["k"]
    results["tsvd_rank_sweep"] = tsvd_sweep
    results["best_tsvd_k"] = best_k

    ridge_sweep = []
    for lam in [0.0, 1e-8, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]:
        fn_l = lambda a, b, ll=lam: solve_svd(a, b, mode="RIDGE", lam=ll)
        res_l = fn_l(A3, ref_lin)
        tr_l = compute_error_metrics(A3 @ res_l["M"], ref_lin)
        lo_l = loocv_eval(cam_noisy, ref_lin, 3, fn_l)
        ho_l = compute_error_metrics(apply_ccm(holdout_cam_lin, res_l["M"], 3), holdout_ref_lin)
        ridge_sweep.append({
            "lambda": lam, "r_eff": res_l["r_eff"],
            "M_fro": float(np.linalg.norm(res_l["M"], "fro")),
            "train_de00": tr_l["de00_mean"], "loocv_de00": lo_l["de00_mean"],
            "holdout_de00": ho_l["de00_mean"],
        })
    best_lam = min([r for r in ridge_sweep if r["lambda"] > 0], key=lambda r: r["loocv_de00"])["lambda"]
    results["ridge_lambda_sweep"] = ridge_sweep
    results["best_ridge_lambda"] = best_lam

    table3 = []
    best_models: Dict[str, Tuple[np.ndarray, int]] = {}
    for d in [1, 2, 3]:
        A = polynomial_features(cam_noisy, degree=d, include_bias=True)
        solvers = [
            ("Normal Eq. (Chol.)",  lambda a, b: solve_normal_equations(a, b, equilibrate=True)),
            ("CGS QR",              lambda a, b: solve_qr_gs(a, b, modified=False, equilibrate=True)),
            ("MGS QR",              lambda a, b: solve_qr_gs(a, b, modified=True, equilibrate=True)),
            ("Householder QR",      lambda a, b: solve_householder_qr(a, b, form_Q=True, equilibrate=True)),
            ("SVD (Moore-Penrose)", lambda a, b: solve_svd(a, b, mode="MP", equilibrate=True)),
        ]
        if d == 3:
            solvers.extend([
                (f"TSVD (k={best_k})",      lambda a, b, kk=best_k: solve_svd(a, b, mode="TSVD", rank_k=kk)),
                (f"Ridge ({best_lam:.0e})", lambda a, b, ll=best_lam: solve_svd(a, b, mode="RIDGE", lam=ll)),
            ])
        for name, fn in solvers:
            row = {"degree": d, "solver": name}
            try:
                res = fn(A, ref_lin)
                if name == "Householder QR":
                    rt = benchmark_runtime(lambda a=A: solve_householder_qr(a, ref_lin, form_Q=False))
                else:
                    rt = benchmark_runtime(lambda a=A, f=fn: f(a, ref_lin))
                M = res["M"]
                tr = compute_error_metrics(A @ M, ref_lin)
                lo = loocv_eval(cam_noisy, ref_lin, d, fn)
                ho = compute_error_metrics(apply_ccm(holdout_cam_lin, M, d), holdout_ref_lin)
                row.update({
                    "status": "OK", "runtime_ms": rt,
                    "eps_orth": None if np.isnan(res["eps_orth"]) else res["eps_orth"],
                    "eps_fac": res["eps_fac"], "M_fro": float(np.linalg.norm(M, "fro")),
                    "r_eff": res["r_eff"],
                    "train_rmse": tr["rmse"], "train_mae": tr["mae"], "train_eta_rel": tr["eta_rel"],
                    "train_de00": tr["de00_mean"], "train_de00_med": tr["de00_median"],
                    "train_de00_p95": tr["de00_p95"], "train_de00_max": tr["de00_max"],
                    "train_oog_pct": tr["oog_pct"],
                    "loocv_rmse": lo["rmse"], "loocv_de00": lo["de00_mean"],
                    "loocv_de00_p95": lo["de00_p95"], "loocv_de00_max": lo["de00_max"],
                    "holdout_rmse": ho["rmse"], "holdout_de00": ho["de00_mean"],
                })
                if d == 1 and name == "Householder QR":
                    best_models["deg1"] = (M, 1)
                elif d == 2 and name == "Householder QR":
                    best_models["deg2_qr"] = (M, 2)
                elif d == 3 and name == "SVD (Moore-Penrose)":
                    best_models["deg3_mp"] = (M, 3)
                elif d == 3 and name.startswith("TSVD"):
                    best_models["deg3_tsvd"] = (M, 3)
                elif d == 3 and name.startswith("Ridge"):
                    best_models["deg3_ridge"] = (M, 3)
            except np.linalg.LinAlgError as e:
                row.update({"status": f"FAILED: {e}"})
            table3.append(row)
    results["table3_solvers"] = table3

    stress_rows = []
    for eps_l in [1e-4, 1e-6, 1e-7, 1e-8]:
        p_t = 10
        A_ill = np.zeros((24, p_t), dtype=np.float64)
        A_ill[0, :] = 1.0
        for j in range(p_t):
            A_ill[j + 1, j] = eps_l
        A_ill[p_t + 1:, :] = 1.0 + 0.1 * rng.normal(size=(24 - p_t - 1, p_t)) * eps_l
        x_true = np.linspace(1.0, 2.0, p_t)[:, None]
        b_ill = A_ill @ x_true
        kap = float(np.linalg.cond(A_ill))
        entry = {"eps": eps_l, "kappa_A": kap, "kappa_ATA": kap ** 2}
        for sname, sfn in [
            ("NormalEq", lambda a, b: solve_normal_equations(a, b, equilibrate=False)),
            ("CGS",      lambda a, b: solve_qr_gs(a, b, modified=False, equilibrate=False)),
            ("MGS",      lambda a, b: solve_qr_gs(a, b, modified=True, equilibrate=False)),
            ("HH_QR",    lambda a, b: solve_householder_qr(a, b, form_Q=True, equilibrate=False, eps_tol=1e-15)),
            ("SVD",      lambda a, b: solve_svd(a, b, mode="MP", equilibrate=False)),
        ]:
            try:
                sr = sfn(A_ill, b_ill)
                entry[sname] = {
                    "rel_err": float(np.linalg.norm(sr["M"] - x_true) / np.linalg.norm(x_true)),
                    "eps_orth": None if np.isnan(sr["eps_orth"]) else sr["eps_orth"],
                }
            except np.linalg.LinAlgError as e:
                entry[sname] = {"failed": str(e)}
        stress_rows.append(entry)
    results["ill_conditioning_stress_test"] = stress_rows

    noise_rows = []
    for sig_n in [0.001, 0.005, 0.01, 0.02, 0.04]:
        rng_n = np.random.default_rng(args.seed + int(sig_n * 100000))
        c_n = forward_synthetic_camera(ref_lin, noise_std=sig_n, rng=rng_n)
        for label, deg, fn in [
            ("Deg-1 Affine (QR)",             1, lambda a, b: solve_householder_qr(a, b)),
            ("Deg-2 PCC (QR)",                2, lambda a, b: solve_householder_qr(a, b)),
            ("Deg-3 PCC (MP/QR)",             3, lambda a, b: solve_svd(a, b, mode="MP")),
            (f"Deg-3 TSVD (k={best_k})",      3, lambda a, b, kk=best_k: solve_svd(a, b, mode="TSVD", rank_k=kk)),
            (f"Deg-3 Ridge ({best_lam:.0e})", 3, lambda a, b, ll=best_lam: solve_svd(a, b, mode="RIDGE", lam=ll)),
        ]:
            A_n = polynomial_features(c_n, degree=deg, include_bias=True)
            res_n = fn(A_n, ref_lin)
            tr_n = compute_error_metrics(A_n @ res_n["M"], ref_lin)
            lo_n = loocv_eval(c_n, ref_lin, deg, fn)
            ho_n = compute_error_metrics(apply_ccm(holdout_cam_lin, res_n["M"], deg), holdout_ref_lin)
            noise_rows.append({
                "sigma_noise": sig_n, "model": label,
                "train_de00": tr_n["de00_mean"], "loocv_de00": lo_n["de00_mean"],
                "holdout_de00": ho_n["de00_mean"], "M_fro": float(np.linalg.norm(res_n["M"], "fro")),
            })
    results["table4_noise_sweep"] = noise_rows

    generate_fig2_pipeline(os.path.join(args.outdir, "fig2_pipeline_diagram.png"))
    generate_fig3_spectra(spectra, spectra_raw, os.path.join(args.outdir, "fig3_singular_spectrum.png"))
    generate_fig4_tradeoff(tsvd_sweep, ridge_sweep, noise_rows, best_k, best_lam,
                           os.path.join(args.outdir, "fig4_sensitivity_tradeoff.png"))
    generate_fig6_colorchecker(ref_lin, cam_noisy, best_models, best_k,
                               os.path.join(args.outdir, "fig6_colorchecker_reconstruction.png"))

    if args.preview or args.raw:
        src_path = args.raw if (args.raw and os.path.exists(args.raw)) else args.preview
        if src_path and os.path.exists(src_path):
            use_sim = not (args.raw and src_path.lower().endswith(".arw") and _has_rawpy())
            results["fig1_stats"] = generate_fig1_visual_comparison(
                src_path, args.preview, best_models, best_k,
                os.path.join(args.outdir, "fig1_before_after_comparison.png"),
                simulate_uncalibrated=use_sim, noise_std=args.noise,
                rng=np.random.default_rng(args.seed + 7),
            )

    if args.analog and os.path.exists(args.analog):
        results["fig5_stats"] = generate_fig5_analog_stresstest(
            args.analog, best_models, best_k,
            os.path.join(args.outdir, "fig5_analog_stresstest.png"),
            analog_label=args.analog_label,
        )

    json_path = os.path.join(args.outdir, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def print_report(res: Dict) -> None:
    print("=" * 94)
    print("EXPERIMENT SUMMARY |", res["metadata"]["source"])
    print("=" * 94)

    print("\n[Cross-Verification vs. numpy.linalg (Deg-2, max |diff|)]")
    for k, v in res["cross_verification_deg2_max_abs_diff"].items():
        print(f"  {k:<25}: {v:.3e}")

    print("\n[TABLE II: Design Matrix Conditioning & Singular Spectrum]")
    print(f"{'Deg':>3} {'p':>3} {'DoF':>4} {'sigma_max(A)':>13} {'sigma_min(A)':>13} {'k2(A)':>11} {'k2(A_s)':>11} {'k2(A_s^T A_s)':>14}")
    for r in res["table2_conditioning"]:
        print(f"{r['degree']:>3} {r['p']:>3} {r['dof']:>4} {r['sigma_max_raw']:>13.4e} {r['sigma_min_raw']:>13.4e} "
              f"{r['kappa_raw']:>11.3e} {r['kappa_scaled']:>11.3e} {r['kappa_scaled_sq']:>14.3e}")

    print("\n[TABLE III: Solver Accuracy, Stability, Runtime & Generalization]")
    print(f"{'Deg':>3} {'Solver':<20} {'ms':>6} {'eps_orth':>10} {'eps_fac':>9} {'||M||_F':>8} {'Tr.RMSE':>8} {'Tr.dE00':>8} {'LOO.dE00':>8} {'HO.dE00':>8} {'OOG%':>6}")
    for r in res["table3_solvers"]:
        if r["status"] != "OK":
            print(f"{r['degree']:>3} {r['solver']:<20} {r['status']}")
            continue
        eo = "   N/A    " if r["eps_orth"] is None else f"{r['eps_orth']:>10.2e}"
        print(f"{r['degree']:>3} {r['solver']:<20} {r['runtime_ms']:>6.3f} {eo} {r['eps_fac']:>9.2e} {r['M_fro']:>8.2f} "
              f"{r['train_rmse']:>8.5f} {r['train_de00']:>8.3f} {r['loocv_de00']:>8.3f} {r['holdout_de00']:>8.3f} {r['train_oog_pct']:>6.2f}")

    print("\n[Ill-Conditioning Stress Test (Unscaled Near-Collinear Matrix)]")
    for r in res["ill_conditioning_stress_test"]:
        print(f"  eps={r['eps']:.0e}  k2(A)={r['kappa_A']:.2e}  k2(A^TA)={r['kappa_ATA']:.2e}")
        for s in ["NormalEq", "CGS", "MGS", "HH_QR", "SVD"]:
            info = r[s]
            if "failed" in info:
                print(f"    {s:<9}: FAILED ({info['failed']})")
            else:
                eo = "N/A" if info["eps_orth"] is None else f"{info['eps_orth']:.2e}"
                print(f"    {s:<9}: rel_err={info['rel_err']:.2e}  eps_orth={eo}")

    print(f"\n[TSVD Rank Sweep (Deg-3, baseline noise) | Best LOOCV k = {res['best_tsvd_k']}]")
    print(f"{'k':>3} {'tau~sig_k':>11} {'k_eff':>10} {'||M||_F':>9} {'Tr.dE00':>8} {'LOO.dE00':>9} {'HO.dE00':>8}")
    for r in res["tsvd_rank_sweep"]:
        print(f"{r['k']:>3} {r['tau_approx']:>11.3e} {r['kappa_eff']:>10.2e} {r['M_fro']:>9.2f} "
              f"{r['train_de00']:>8.3f} {r['loocv_de00']:>9.3f} {r['holdout_de00']:>8.3f}")

    print(f"\n[Ridge Lambda Sweep (Deg-3, baseline noise) | Best LOOCV lam = {res['best_ridge_lambda']:.0e}]")
    print(f"{'lambda':>9} {'r_eff':>6} {'||M||_F':>9} {'Tr.dE00':>8} {'LOO.dE00':>9} {'HO.dE00':>8}")
    for r in res["ridge_lambda_sweep"]:
        print(f"{r['lambda']:>9.1e} {r['r_eff']:>6.2f} {r['M_fro']:>9.2f} "
              f"{r['train_de00']:>8.3f} {r['loocv_de00']:>9.3f} {r['holdout_de00']:>8.3f}")

    print("\n[Noise Sweep (LOOCV mean Delta E_00)]")
    bk, bl = res["best_tsvd_k"], res["best_ridge_lambda"]
    models_order = ["Deg-1 Affine (QR)", "Deg-2 PCC (QR)", "Deg-3 PCC (MP/QR)", f"Deg-3 TSVD (k={bk})", f"Deg-3 Ridge ({bl:.0e})"]
    print(f"{'sigma':>7} " + " ".join(f"{m:>19}" for m in models_order))
    for sg in sorted({r["sigma_noise"] for r in res["table4_noise_sweep"]}):
        vals = {r["model"]: r["loocv_de00"] for r in res["table4_noise_sweep"] if r["sigma_noise"] == sg}
        print(f"{sg:>7.3f} " + " ".join(f"{vals[m]:>19.3f}" for m in models_order))

    if "fig1_stats" in res:
        print("\n[Fig. 1 Visual Transfer Stats]", json.dumps(res["fig1_stats"], indent=2))
    if "fig5_stats" in res:
        print("\n[Fig. 5 Analog Stress-Test Stats]", json.dumps(res["fig5_stats"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera Color Calibration Experiment (QR vs. SVD)")
    parser.add_argument("--csv", type=str, default=None, help="Optional ColorChecker linear CSV dataset.")
    parser.add_argument("--raw", type=str, default=None, help="Path to local .ARW RAW capture for Fig. 1.")
    parser.add_argument("--preview", type=str, default=None, help="Fallback JPG/PNG preview for Fig. 1.")
    parser.add_argument("--analog", type=str, default=None, help="Analog devscan JPEG for Fig. 5 stress-test.")
    parser.add_argument("--analog-label", type=str, default=None, help="Optional caption label for analog image.")
    parser.add_argument("--noise", type=float, default=0.01, help="Synthetic Gaussian sensor noise std.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--outdir", type=str, default=".", help="Output directory for figures and JSON.")
    args = parser.parse_args()

    res = run_all_experiments(args)
    print_report(res)


if __name__ == "__main__":
    main()