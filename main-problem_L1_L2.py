#!/usr/bin/env python3
"""
Image Deblurring via L1/L2 Gradient Regularization
===================================================

Implementation of three ADMM-based algorithms:
  1. ADMM-ADMM  (inner X-solve via FFT)
  2. ADMM-PDPF
  3. Stochastic ADMM-PDPF

Solves:
    X* = argmin_X  sum_i ||H_i X - f_i||^2  +  nu * ||DX||_1 / ||DX||_2

All X-subproblems that admit closed-form solutions are handled
exactly in the Fourier domain, eliminating the need for iterative
inner gradient-descent loops.
Release by Zaabouli et al. 2026
"""

import numpy as np
from numpy.fft import fft2, ifft2, fftshift
from scipy.signal import fftconvolve
import matplotlib.image as mpimg
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage import data, color, img_as_float
from skimage.transform import resize
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')


# ================================================================
#                    UTILITY FUNCTIONS
# ================================================================

def generate_gaussian_kernel(size, sigma=1.5):
    """
    Generate a normalised 2D Gaussian blur kernel.

    Parameters
    ----------
    size : tuple (h, w)
        Spatial extent of the kernel.
    sigma : float
        Standard deviation.

    Returns
    -------
    kernel : ndarray of shape (h, w)
    """
    h, w = size
    y = np.arange(h) - (h - 1) / 2.0
    x = np.arange(w) - (w - 1) / 2.0
    X, Y = np.meshgrid(x, y)
    kernel = np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel


def apply_blur(image, kernel):
    """Convolve image with kernel (periodic boundary via FFT)."""
    h, w = image.shape
    return np.real(ifft2(fft2(image) * fft2(kernel, s=(h, w))))


def apply_blur_transpose(image, kernel):
    """Adjoint (correlation) of the blur operator."""
    h, w = image.shape
    H = fft2(kernel, s=(h, w))
    return np.real(ifft2(np.conj(H) * fft2(image)))


# ---- Finite-difference operators (periodic boundaries) ----

def forward_diff_x(X):
    """Horizontal forward difference."""
    return np.roll(X, -1, axis=1) - X


def forward_diff_y(X):
    """Vertical forward difference."""
    return np.roll(X, -1, axis=0) - X


def backward_diff_x(X):
    """Adjoint of forward_diff_x."""
    return np.roll(X, 1, axis=1) - X


def backward_diff_y(X):
    """Adjoint of forward_diff_y."""
    return np.roll(X, 1, axis=0) - X


def gradient_operator(X):
    """Discrete gradient  D X = (D_x X, D_y X)."""
    return forward_diff_x(X), forward_diff_y(X)


def divergence_operator(Px, Py):
    """Negative divergence  D^T [Px; Py]  (adjoint of gradient)."""
    return backward_diff_x(Px) + backward_diff_y(Py)


# ---- Fourier representations of the difference operators ----

def _diff_filters_fft(h, w):
    """
    Return the DFT of the forward-difference filters used in
    forward_diff_x / forward_diff_y.

    These are the *same* 3×3 stencils used by solve_x_fft so that
    the spatial and Fourier computations are fully consistent.
    """
    kx = np.array([[0, 0, 0],
                    [0, -1, 1],
                    [0, 0, 0]], dtype=float)
    ky = np.array([[0, 0, 0],
                    [0, -1, 0],
                    [0, 1, 0]], dtype=float)
    Dx_fft = fft2(kx, s=(h, w))
    Dy_fft = fft2(ky, s=(h, w))
    return Dx_fft, Dy_fft


# ---- Norms and objective ----

def gradient_norm_l1(X):
    Dx, Dy = gradient_operator(X)
    return np.sum(np.abs(Dx)) + np.sum(np.abs(Dy))


def gradient_norm_l2(X):
    Dx, Dy = gradient_operator(X)
    return np.sqrt(np.sum(Dx ** 2) + np.sum(Dy ** 2))


def l1_over_l2_ratio(X):
    l1 = gradient_norm_l1(X)
    l2 = gradient_norm_l2(X)
    return l1 / l2 if l2 > 1e-15 else 0.0


def soft_threshold(z, mu):
    """Proximal operator of mu * || . ||_1."""
    return np.sign(z) * np.maximum(np.abs(z) - mu, 0.0)


def compute_objective(X, kernels, observations, nu):
    """F(X) = sum_i ||H_i X - f_i||^2  +  nu * ||DX||_1 / ||DX||_2."""
    fidelity = sum(np.sum((apply_blur(X, k) - f) ** 2)
                   for k, f in zip(kernels, observations))
    return fidelity + nu * l1_over_l2_ratio(X)


# ================================================================
#        FFT-BASED EXACT SOLVE FOR THE X-SUBPROBLEM
# ================================================================

def solve_x_fft(kernels, observations, S, U, d, y,
                eta, gamma_inner):
    """
    Solve the X-subproblem *exactly* in the Fourier domain.

    The subproblem reads

        min_X  sum_i ||H_i X - f_i||^2
             + (eta / 2)  ||D X - S + U||^2
             + (gamma / 2)||D X - d + y||^2

    Setting the gradient to zero yields a diagonal system in the
    Fourier domain, solved by component-wise division.
    """
    h, w = observations[0].shape
    Dx_fft, Dy_fft = _diff_filters_fft(h, w)

    # ---- numerator (right-hand side) ----
    num = np.zeros((h, w), dtype=complex)
    for kernel, f in zip(kernels, observations):
        H = fft2(kernel, s=(h, w))
        num += 2.0 * np.conj(H) * fft2(f)

    reg_x = eta * (S[0] - U[0]) + gamma_inner * (d[0] - y[0])
    reg_y = eta * (S[1] - U[1]) + gamma_inner * (d[1] - y[1])
    num += np.conj(Dx_fft) * fft2(reg_x) + \
           np.conj(Dy_fft) * fft2(reg_y)

    # ---- denominator (system matrix) ----
    den = np.zeros((h, w), dtype=complex)
    for kernel in kernels:
        H = fft2(kernel, s=(h, w))
        den += 2.0 * np.conj(H) * H

    laplacian = np.conj(Dx_fft) * Dx_fft + \
                np.conj(Dy_fft) * Dy_fft
    den += (eta + gamma_inner) * laplacian

    # ---- solve ----
    X_new = np.real(ifft2(num / (den + 1e-10)))
    return X_new


def solve_x_fft_pdpf(kernels, observations, S, U, eta):
    """
    FFT-based exact solve for the PDPF variant (no inner d, y).

    min_X  sum_i ||H_i X - f_i||^2  +  (eta/2)||DX - S + U||^2

    Used as initialiser for the PDPF inner loop.
    """
    h, w = observations[0].shape
    Dx_fft, Dy_fft = _diff_filters_fft(h, w)

    num = np.zeros((h, w), dtype=complex)
    for kernel, f in zip(kernels, observations):
        H = fft2(kernel, s=(h, w))
        num += 2.0 * np.conj(H) * fft2(f)

    reg_x = eta * (S[0] - U[0])
    reg_y = eta * (S[1] - U[1])
    num += np.conj(Dx_fft) * fft2(reg_x) + \
           np.conj(Dy_fft) * fft2(reg_y)

    den = np.zeros((h, w), dtype=complex)
    for kernel in kernels:
        H = fft2(kernel, s=(h, w))
        den += 2.0 * np.conj(H) * H
    den += eta * (np.conj(Dx_fft) * Dx_fft +
                  np.conj(Dy_fft) * Dy_fft)

    return np.real(ifft2(num / (den + 1e-10)))


# ================================================================
#              S-SUBPROBLEM (Cardano solve)
# ================================================================

def update_S(DX, U, eta, a):
    """
    Closed-form S-update via Cardano's formula.

    Solves   min_S  a / ||S||_2  +  (eta/2)||S - q||^2
    where  q = DX + U,  a = nu * ||DX||_1.
    """
    qx = DX[0] + U[0]
    qy = DX[1] + U[1]
    q_norm = np.sqrt(np.sum(qx ** 2) + np.sum(qy ** 2))

    if q_norm < 1e-15:
        target = (a / eta) ** (1.0 / 3.0) if a > 0 else 1e-6
        vx = np.random.randn(*DX[0].shape)
        vy = np.random.randn(*DX[1].shape)
        v_norm = np.sqrt(np.sum(vx ** 2) + np.sum(vy ** 2))
        if v_norm > 1e-15:
            vx *= target / v_norm
            vy *= target / v_norm
        return (vx, vy)

    beta = a / (eta * q_norm ** 3)
    disc = (27 * beta + 2) ** 2 - 4
    disc = max(disc, 0.0)
    theta = ((27 * beta + 2 + np.sqrt(disc)) / 2.0) ** (1.0 / 3.0)
    gamma_k = 1.0 / 3.0 + (1.0 / 3.0) * (
        theta + 1.0 / theta) if abs(theta) > 1e-15 else 1.0

    return (gamma_k * qx, gamma_k * qy)


# ================================================================
#                 GRADIENT OF g2
# ================================================================

def compute_grad_g2_full(X, kernels, observations, eta, S, U):
    """
    Full gradient of  g2(X) = sum_i ||H_i X - f_i||^2
                            + (eta/2)||DX - S + U||^2.
    """
    h, w = X.shape
    grad = np.zeros_like(X)
    for kernel, f in zip(kernels, observations):
        H = fft2(kernel, s=(h, w))
        X_fft = fft2(X)
        res_fft = H * X_fft - fft2(f)
        grad += 2.0 * np.real(ifft2(np.conj(H) * res_fft))

    Dx, Dy = gradient_operator(X)
    grad += eta * divergence_operator(Dx - S[0] + U[0],
                                       Dy - S[1] + U[1])
    return grad


def compute_grad_g2_stochastic(X, kernels, observations,
                                eta, S, U, batch_indices):
    """
    Stochastic (mini-batch) gradient of g2.
    """
    h, w = X.shape
    n = len(kernels)
    p = len(batch_indices)
    scale = float(n) / float(p)

    grad = np.zeros_like(X)
    X_fft = fft2(X)
    for idx in batch_indices:
        H = fft2(kernels[idx], s=(h, w))
        res_fft = H * X_fft - fft2(observations[idx])
        grad += 2.0 * scale / n * np.real(
            ifft2(np.conj(H) * res_fft))

    Dx, Dy = gradient_operator(X)
    grad += eta * divergence_operator(Dx - S[0] + U[0],
                                       Dy - S[1] + U[1])
    return grad


# ================================================================
#          LIPSCHITZ CONSTANT ESTIMATION FOR g2
# ================================================================

def estimate_lipschitz(kernels, eta, shape):
    """
    Upper bound on the Lipschitz constant of nabla g2:

        L = 2 * sum_i ||H_i||^2  +  eta * ||D||^2

    Everything is computed in the Fourier domain.
    """
    h, w = shape
    Dx_fft, Dy_fft = _diff_filters_fft(h, w)

    max_H = 0.0
    for kernel in kernels:
        H = fft2(kernel, s=(h, w))
        max_H += 2.0 * np.max(np.abs(H) ** 2)

    max_D = np.max(np.abs(Dx_fft) ** 2 + np.abs(Dy_fft) ** 2)
    return max_H + eta * max_D


# ================================================================
#              ALGORITHM 1:  ADMM-ADMM  (FFT inner solve)
# ================================================================

def admm_admm(kernels, observations, nu,
              eta=0.5, gamma_inner=0.5,
              K_max=300, J_max=30,
              eps_outer=1e-5, eps_inner=1e-5,
              ground_truth=None, verbose=True):
    """
    ADMM-ADMM: outer ADMM splits L1/L2 ratio; inner ADMM
    handles the L1 + quadratic subproblem with an FFT-based
    exact X-solve at each inner step.
    """
    if verbose:
        print("=" * 65)
        print("  ADMM-ADMM  (FFT inner solve)")
        print("=" * 65)

    shape = observations[0].shape

    # ---- initialise ----
    X = np.mean(observations, axis=0)
    Dx, Dy = gradient_operator(X)
    S = (Dx.copy(), Dy.copy())
    U = (np.zeros(shape), np.zeros(shape))
    d = (np.zeros(shape), np.zeros(shape))
    y = (np.zeros(shape), np.zeros(shape))

    history = {'objective': [], 'rel_change': [],
               'psnr': [], 'ssim': [], 'time': []}
    t0 = time.time()

    for k in range(K_max):
        X_old = X.copy()

        S_norm = np.sqrt(np.sum(S[0] ** 2) + np.sum(S[1] ** 2))
        S_norm = max(S_norm, 1e-15)
        threshold = nu / (gamma_inner * S_norm)

        # ---- inner ADMM loop ----
        for j in range(J_max):
            X_prev = X.copy()

            # X-update (exact FFT solve)
            X = solve_x_fft(kernels, observations,
                            S, U, d, y, eta, gamma_inner)

            # d-update (soft thresholding)
            Dx, Dy = gradient_operator(X)
            d = (soft_threshold(Dx + y[0], threshold),
                 soft_threshold(Dy + y[1], threshold))

            # y-update
            y = (y[0] + Dx - d[0],
                 y[1] + Dy - d[1])

            # convergence check
            diff = np.linalg.norm(X - X_prev)
            if np.linalg.norm(X) > 1e-15:
                if diff / np.linalg.norm(X) < eps_inner:
                    break

        # ---- S-update ----
        Dx, Dy = gradient_operator(X)
        DX_l1 = np.sum(np.abs(Dx)) + np.sum(np.abs(Dy))
        S = update_S((Dx, Dy), U, eta, nu * DX_l1)

        # ---- U-update ----
        U = (U[0] + Dx - S[0], U[1] + Dy - S[1])

        # ---- record ----
        elapsed = time.time() - t0
        obj = compute_objective(X, kernels, observations, nu)
        rel = np.linalg.norm(X - X_old) / max(
            np.linalg.norm(X), 1e-15)
        history['objective'].append(obj)
        history['rel_change'].append(rel)
        history['time'].append(elapsed)
        if ground_truth is not None:
            Xc = np.clip(X, 0, 1)
            history['psnr'].append(
                psnr(ground_truth, Xc, data_range=1.0))
            history['ssim'].append(
                ssim(ground_truth, Xc, data_range=1.0))

        if verbose and (k % 25 == 0 or k == K_max - 1):
            pstr = (f"  PSNR={history['psnr'][-1]:.2f}"
                    if ground_truth is not None else "")
            print(f"  k={k:4d} | obj={obj:.4e} | "
                  f"rel={rel:.3e} | t={elapsed:.1f}s{pstr}")

        if rel < eps_outer and k > 5:
            if verbose:
                print(f"  Converged at k={k}.")
            break

    return np.clip(X, 0, 1), history


# ================================================================
#              ALGORITHM 2:  ADMM-PDPF
# ================================================================

def admm_pdpf(kernels, observations, nu,
              eta=0.5, lam=None, gamma_step=None,
              K_max=300, J_max=80,
              eps_outer=1e-5, eps_inner=1e-5,
              ground_truth=None, verbose=True):
    """
    ADMM-PDPF: outer ADMM + deterministic Primal-Dual Fixed Point
    inner solver for the X-subproblem.
    """
    if verbose:
        print("=" * 65)
        print("  ADMM-PDPF")
        print("=" * 65)

    shape = observations[0].shape

    # ---- step-size selection ----
    L = estimate_lipschitz(kernels, eta, shape)
    if gamma_step is None:
        gamma_step = 1.0 / L          # safe choice < 2/L
    if lam is None:
        lam = 0.125                    # < 1/||D||^2 = 1/8

    if verbose:
        print(f"  Lipschitz L={L:.2f}  =>  gamma={gamma_step:.6f}, "
              f"lambda={lam:.4f}")

    # ---- initialise ----
    X = solve_x_fft_pdpf(kernels, observations,
                          (np.zeros(shape), np.zeros(shape)),
                          (np.zeros(shape), np.zeros(shape)), eta)
    Dx, Dy = gradient_operator(X)
    S = (Dx.copy(), Dy.copy())
    U = (np.zeros(shape), np.zeros(shape))
    V = (np.zeros(shape), np.zeros(shape))

    history = {'objective': [], 'rel_change': [],
               'psnr': [], 'ssim': [], 'time': []}
    t0 = time.time()

    for k in range(K_max):
        X_old = X.copy()

        S_norm = max(np.sqrt(np.sum(S[0] ** 2) +
                             np.sum(S[1] ** 2)), 1e-15)
        mu = nu / S_norm

        # ---- inner PDPF loop ----
        for j in range(J_max):
            X_prev = X.copy()

            # step 1: gradient descent on g2
            grad = compute_grad_g2_full(X, kernels, observations,
                                         eta, S, U)
            X_half = X - gamma_step * grad

            # step 2: dual proximal update
            Dx_h, Dy_h = gradient_operator(X_half)
            div_V = divergence_operator(V[0], V[1])
            DdV_x, DdV_y = gradient_operator(div_V)

            arg_x = Dx_h + V[0] - lam * DdV_x
            arg_y = Dy_h + V[1] - lam * DdV_y

            prox_thr = gamma_step * mu / lam
            V = (arg_x - soft_threshold(arg_x, prox_thr),
                 arg_y - soft_threshold(arg_y, prox_thr))

            # step 3: primal correction
            X = X_half - lam * divergence_operator(V[0], V[1])

            diff = np.linalg.norm(X - X_prev)
            if np.linalg.norm(X) > 1e-15:
                if diff / np.linalg.norm(X) < eps_inner:
                    break

        # ---- S-update ----
        Dx, Dy = gradient_operator(X)
        DX_l1 = np.sum(np.abs(Dx)) + np.sum(np.abs(Dy))
        S = update_S((Dx, Dy), U, eta, nu * DX_l1)

        # ---- U-update ----
        U = (U[0] + Dx - S[0], U[1] + Dy - S[1])

        # ---- record ----
        elapsed = time.time() - t0
        obj = compute_objective(X, kernels, observations, nu)
        rel = np.linalg.norm(X - X_old) / max(
            np.linalg.norm(X), 1e-15)
        history['objective'].append(obj)
        history['rel_change'].append(rel)
        history['time'].append(elapsed)
        if ground_truth is not None:
            Xc = np.clip(X, 0, 1)
            history['psnr'].append(
                psnr(ground_truth, Xc, data_range=1.0))
            history['ssim'].append(
                ssim(ground_truth, Xc, data_range=1.0))

        if verbose and (k % 25 == 0 or k == K_max - 1):
            pstr = (f"  PSNR={history['psnr'][-1]:.2f}"
                    if ground_truth is not None else "")
            print(f"  k={k:4d} | obj={obj:.4e} | "
                  f"rel={rel:.3e} | t={elapsed:.1f}s{pstr}")

        if rel < eps_outer and k > 5:
            if verbose:
                print(f"  Converged at k={k}.")
            break

    return np.clip(X, 0, 1), history


# ================================================================
#         ALGORITHM 3:  STOCHASTIC ADMM-PDPF
# ================================================================

def stochastic_admm_pdpf(kernels, observations, nu,
                          eta=0.5, lam=None,
                          c=None, alpha=0.6,
                          batch_size=2,
                          K_max=300, J_max=120,
                          eps_outer=1e-5, eps_inner=1e-5,
                          ground_truth=None, verbose=True):
    """
    Stochastic ADMM-PDPF: outer ADMM + stochastic PDPF inner
    solver with diminishing step sizes.
    """
    if verbose:
        print("=" * 65)
        print("  Stochastic ADMM-PDPF")
        print("=" * 65)

    shape = observations[0].shape
    n = len(kernels)
    p = min(batch_size, n)

    # build batch index lists
    indices = np.arange(n)
    n_batches = max(n // p, 1)
    batches = [indices[i * p:(i + 1) * p].tolist()
               for i in range(n_batches)]
    if n % p != 0:
        batches.append(indices[n_batches * p:].tolist())
        n_batches = len(batches)

    # step-size defaults
    L = estimate_lipschitz(kernels, eta, shape)
    if lam is None:
        lam = 0.125
    if c is None:
        c = 1.0 / L

    if verbose:
        print(f"  L={L:.2f}, c={c:.6f}, alpha={alpha}, "
              f"lambda={lam:.4f}, batch={p}/{n}")

    # ---- initialise ----
    X = solve_x_fft_pdpf(kernels, observations,
                          (np.zeros(shape), np.zeros(shape)),
                          (np.zeros(shape), np.zeros(shape)), eta)
    Dx, Dy = gradient_operator(X)
    S = (Dx.copy(), Dy.copy())
    U = (np.zeros(shape), np.zeros(shape))
    V = (np.zeros(shape), np.zeros(shape))

    history = {'objective': [], 'rel_change': [],
               'psnr': [], 'ssim': [], 'time': []}
    t0 = time.time()

    for k in range(K_max):
        X_old = X.copy()

        S_norm = max(np.sqrt(np.sum(S[0] ** 2) +
                             np.sum(S[1] ** 2)), 1e-15)
        mu = nu / S_norm

        # ---- inner stochastic PDPF ----
        for j in range(1, J_max + 1):
            X_prev = X.copy()

            gamma_j = c / (j ** alpha)

            # random batch
            bi = np.random.randint(0, n_batches)
            sel = batches[bi]

            # step 1: stochastic gradient descent
            sg = compute_grad_g2_stochastic(
                X, kernels, observations, eta, S, U, sel)
            X_half = X - gamma_j * sg

            # step 2: dual update with momentum scaling
            Dx_h, Dy_h = gradient_operator(X_half)
            momentum = ((j - 1) / j) ** alpha if j >= 2 else 1.0

            div_V = divergence_operator(V[0], V[1])
            DdV_x, DdV_y = gradient_operator(div_V)

            arg_x = Dx_h + momentum * (V[0] - lam * DdV_x)
            arg_y = Dy_h + momentum * (V[1] - lam * DdV_y)

            prox_thr = gamma_j * mu / lam
            scale = lam / gamma_j if gamma_j > 1e-15 else 1.0
            V = (scale * (arg_x - soft_threshold(arg_x, prox_thr)),
                 scale * (arg_y - soft_threshold(arg_y, prox_thr)))

            # step 3: primal correction
            X = X_half - lam * divergence_operator(V[0], V[1])

            diff = np.linalg.norm(X - X_prev)
            if np.linalg.norm(X) > 1e-15:
                if diff / np.linalg.norm(X) < eps_inner:
                    break

        # ---- S-update ----
        Dx, Dy = gradient_operator(X)
        DX_l1 = np.sum(np.abs(Dx)) + np.sum(np.abs(Dy))
        S = update_S((Dx, Dy), U, eta, nu * DX_l1)

        # ---- U-update ----
        U = (U[0] + Dx - S[0], U[1] + Dy - S[1])

        # ---- record ----
        elapsed = time.time() - t0
        obj = compute_objective(X, kernels, observations, nu)
        rel = np.linalg.norm(X - X_old) / max(
            np.linalg.norm(X), 1e-15)
        history['objective'].append(obj)
        history['rel_change'].append(rel)
        history['time'].append(elapsed)
        if ground_truth is not None:
            Xc = np.clip(X, 0, 1)
            history['psnr'].append(
                psnr(ground_truth, Xc, data_range=1.0))
            history['ssim'].append(
                ssim(ground_truth, Xc, data_range=1.0))

        if verbose and (k % 25 == 0 or k == K_max - 1):
            pstr = (f"  PSNR={history['psnr'][-1]:.2f}"
                    if ground_truth is not None else "")
            print(f"  k={k:4d} | obj={obj:.4e} | "
                  f"rel={rel:.3e} | t={elapsed:.1f}s{pstr}")

        if rel < eps_outer and k > 5:
            if verbose:
                print(f"  Converged at k={k}.")
            break

    return np.clip(X, 0, 1), history


# ================================================================
#              EXPERIMENT SETUP & VISUALISATION
# ================================================================

def create_test_problem(image, kernel_specs, noise_std=0.01,
                        sigma_blur=1.5):
    """Generate multi-frame blurred + noisy observations."""
    kernels, observations = [], []
    for spec in kernel_specs:
        k = generate_gaussian_kernel(spec, sigma=sigma_blur)
        kernels.append(k)
        blurred = apply_blur(image, k)
        noisy = blurred + noise_std * np.random.randn(*image.shape)
        observations.append(np.clip(noisy, 0, 1))
    return kernels, observations


def plot_results(gt, observations, results, names, save=None):
    """Side-by-side visual comparison with zoom."""
    n = len(results)
    fig, axes = plt.subplots(2, n + 2, figsize=(4 * (n + 2), 7))

    axes[0, 0].imshow(gt, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Ground truth', fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(observations[0], cmap='gray', vmin=0, vmax=1)
    p0 = psnr(gt, observations[0], data_range=1.0)
    axes[0, 1].set_title(f'Blurred\nPSNR={p0:.2f}')
    axes[0, 1].axis('off')

    for i, (res, nm) in enumerate(zip(results, names)):
        p = psnr(gt, res, data_range=1.0)
        s = ssim(gt, res, data_range=1.0)
        axes[0, i + 2].imshow(res, cmap='gray', vmin=0, vmax=1)
        axes[0, i + 2].set_title(
            f'{nm}\nPSNR={p:.2f}  SSIM={s:.3f}',
            fontweight='bold', fontsize=9)
        axes[0, i + 2].axis('off')

    # zoom
    h, w = gt.shape
    r1, r2 = h // 4, 3 * h // 4
    c1, c2 = w // 4, 3 * w // 4

    axes[1, 0].imshow(gt[r1:r2, c1:c2], cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title('Zoom: GT', fontsize=9)
    axes[1, 0].axis('off')
    axes[1, 1].imshow(observations[0][r1:r2, c1:c2],
                       cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title('Zoom: blurred', fontsize=9)
    axes[1, 1].axis('off')
    for i, (res, nm) in enumerate(zip(results, names)):
        axes[1, i + 2].imshow(res[r1:r2, c1:c2],
                               cmap='gray', vmin=0, vmax=1)
        axes[1, i + 2].set_title(f'Zoom: {nm}', fontsize=9)
        axes[1, i + 2].axis('off')

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches='tight')
    plt.show()


def plot_convergence(histories, names, save=None):
    """Convergence curves: objective, relative change, PSNR."""
    has_psnr = all(len(h['psnr']) > 0 for h in histories)
    ncols = 4 if has_psnr else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.5))
    colors = ['#1976D2', '#F57C00', '#D32F2F', '#388E3C']

    for h, nm, col in zip(histories, names, colors):
        axes[0].semilogy(h['objective'], label=nm,
                          color=col, linewidth=1.5)
    axes[0].set_xlabel('Outer iteration')
    axes[0].set_ylabel('Objective')
    axes[0].set_title('Objective convergence', fontweight='bold')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    for h, nm, col in zip(histories, names, colors):
        axes[1].semilogy(h['rel_change'], label=nm,
                          color=col, linewidth=1.5)
    axes[1].set_xlabel('Outer iteration')
    axes[1].set_ylabel('Relative change')
    axes[1].set_title('Relative change', fontweight='bold')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    for h, nm, col in zip(histories, names, colors):
        axes[2].semilogy(h['time'], h['objective'], label=nm,
                          color=col, linewidth=1.5)
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Objective')
    axes[2].set_title('Objective vs time', fontweight='bold')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)

    if has_psnr:
        for h, nm, col in zip(histories, names, colors):
            axes[3].plot(h['psnr'], label=nm,
                          color=col, linewidth=1.5)
        axes[3].set_xlabel('Outer iteration')
        axes[3].set_ylabel('PSNR (dB)')
        axes[3].set_title('PSNR evolution', fontweight='bold')
        axes[3].legend(fontsize=8)
        axes[3].grid(True, alpha=0.25)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches='tight')
    plt.show()


def plot_error_maps(gt, results, names, save=None):
    """Pixel-wise absolute error maps."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for i, (res, nm) in enumerate(zip(results, names)):
        err = np.abs(gt - res)
        im = axes[i].imshow(err, cmap='hot', vmin=0,
                            vmax=np.percentile(err, 99))
        axes[i].set_title(f'|Error|: {nm}', fontsize=10)
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
    plt.suptitle('Absolute reconstruction error', fontweight='bold')
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches='tight')
    plt.show()


def plot_kernels(kernels, specs):
    """Visualise the blur kernels."""
    n = len(kernels)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 2.5))
    if n == 1:
        axes = [axes]
    for i, (k, s) in enumerate(zip(kernels, specs)):
        axes[i].imshow(k, cmap='hot', interpolation='nearest')
        axes[i].set_title(f'$H_{{{i+1}}}$: {s[0]}×{s[1]}',
                          fontsize=10)
        axes[i].axis('off')
    plt.suptitle('Gaussian blur kernels  ($\\sigma=1.5$)',
                 fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.show()


def print_metrics_table(gt, results, names, times):
    """Pretty-print a comparison table."""
    print("\n" + "=" * 75)
    print(f"{'Method':<28s}{'PSNR (dB)':>10s}{'SSIM':>10s}"
          f"{'Time (s)':>10s}{'L1/L2':>10s}")
    print("-" * 75)
    for res, nm, t in zip(results, names, times):
        p = psnr(gt, res, data_range=1.0)
        s = ssim(gt, res, data_range=1.0)
        r = l1_over_l2_ratio(res)
        print(f"{nm:<28s}{p:>10.2f}{s:>10.4f}{t:>10.2f}{r:>10.2f}")
    print("=" * 75)


def plot_l1l2_geometry():
    """Level-set comparison of L1, L2, L1/L2, L0."""
    fig, ax = plt.subplots(figsize=(6, 6))
    theta = np.linspace(0, 2 * np.pi, 1000)

    ax.plot(np.cos(theta), np.sin(theta), 'b--', lw=1.5,
            label='$L_2$ ball')
    ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0],
            color='teal', lw=2, label='$L_1$ ball')

    r = np.array([1.0 / ((np.abs(np.cos(t)) + np.abs(np.sin(t)))
                          / np.sqrt(np.cos(t) ** 2 + np.sin(t) ** 2
                                    + 1e-12))
                   for t in theta])
    ax.plot(r * np.cos(theta), r * np.sin(theta), 'r-', lw=2.5,
            label='$L_1/L_2$ level set')
    ax.plot([-1.3, 1.3], [0, 0], color='orange', lw=3, alpha=.7,
            label='$L_0$ "ball"')
    ax.plot([0, 0], [-1.3, 1.3], color='orange', lw=3, alpha=.7)

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect('equal')
    ax.legend(fontsize=11, loc='upper right')
    ax.set_xlabel('$z_1$')
    ax.set_ylabel('$z_2$')
    ax.set_title('Sparsity-inducing norm comparison',
                 fontweight='bold')
    ax.grid(True, alpha=.2)
    plt.tight_layout()
    plt.show()


def plot_step_profiles():
    """Diminishing step-size curves."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    j = np.arange(1, 501)
    for a, c in zip([0.3, 0.5, 0.7, 0.9],
                     ['#1976D2', '#4CAF50', '#FF9800', '#D32F2F']):
        ax.plot(j, 1.0 / j ** a, color=c, lw=2,
                label=f'$\\alpha={a}$')
    ax.set_xlabel('Iteration $j$')
    ax.set_ylabel('$\\gamma_j = c/j^\\alpha$')
    ax.set_title('Diminishing step-size profiles', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=.3)
    ax.set_xlim(1, 500)
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.show()


# ================================================================
#                            MAIN
# ================================================================

def main():
    print("=" * 75)
    print("  IMAGE DEBLURRING VIA L1/L2 GRADIENT REGULARISATION")
    print("  Comparison: ADMM-ADMM  |  ADMM-PDPF  |  Stoch ADMM-PDPF")
    print("=" * 75)

    # ---- illustrations ----
    plot_l1l2_geometry()
    plot_step_profiles()

    # ---- test image ----
    image_raw = mpimg.imread('260081.jpg')

    # Convert to grayscale if it's RGB
    if image_raw.ndim == 3:
       image = np.dot(image_raw[...,:3], [0.2989, 0.5870, 0.1140])
    else:
       image = image_raw
       image = resize(image, (256, 256), anti_aliasing=True)
       image = np.clip(image, 0, 1)
    print(f"\nImage size: {image.shape}")

    # ---- kernels & observations ----
    kernel_specs = [(3, 5), (5, 5), (7, 5),
                    (8, 6), (7, 7), (8, 5)]
    noise_std = 0.01
    np.random.seed(42)
    kernels, observations = create_test_problem(
        image, kernel_specs, noise_std=noise_std)

    plot_kernels(kernels, kernel_specs)
    for i, obs in enumerate(observations):
        print(f"  Frame {i + 1}  blurred PSNR = "
              f"{psnr(image, obs, data_range=1.0):.2f} dB")

    # ---- shared hyper-parameters ----
    nu = 2e-3
    eta = 0.5
    K_max = 200
    eps = 1e-5

    results, histories, names, times = [], [], [], []

    # ---- ADMM-ADMM ----
    print()
    t0 = time.time()
    X1, h1 = admm_admm(kernels, observations, nu,
                        eta=eta, gamma_inner=0.5,
                        K_max=K_max, J_max=30,
                        eps_outer=eps, eps_inner=eps,
                        ground_truth=image)
    t1 = time.time() - t0
    results.append(X1)
    histories.append(h1)
    names.append('ADMM-ADMM')
    times.append(t1)

    # ---- ADMM-PDPF ----
    print()
    t0 = time.time()
    X2, h2 = admm_pdpf(kernels, observations, nu,
                        eta=eta,
                        K_max=K_max, J_max=60,
                        eps_outer=eps, eps_inner=eps,
                        ground_truth=image)
    t2 = time.time() - t0
    results.append(X2)
    histories.append(h2)
    names.append('ADMM-PDPF')
    times.append(t2)

    # ---- Stochastic ADMM-PDPF ----
    print()
    t0 = time.time()
    X3, h3 = stochastic_admm_pdpf(
        kernels, observations, nu,
        eta=eta, alpha=0.6, batch_size=2,
        K_max=K_max, J_max=100,
        eps_outer=eps, eps_inner=eps,
        ground_truth=image)
    t3 = time.time() - t0
    results.append(X3)
    histories.append(h3)
    names.append('Stoch ADMM-PDPF')
    times.append(t3)

    # ---- evaluation ----
    print_metrics_table(image, results, names, times)
    plot_results(image, observations, results, names,
                 save='deblurring_comparison.png')
    plot_convergence(histories, names,
                     save='convergence_curves.png')
    plot_error_maps(image, results, names,
                    save='error_maps.png')

    # ---- PSNR & time bar charts ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    psnr_vals = [psnr(image, r, data_range=1.0) for r in results]
    cols = ['#1976D2', '#F57C00', '#D32F2F']
    bars = ax1.bar(names, psnr_vals, color=cols, alpha=.85,
                    edgecolor='k', linewidth=.6)
    for b, v in zip(bars, psnr_vals):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height(),
                 f'{v:.2f}', ha='center', va='bottom',
                 fontweight='bold', fontsize=10)
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('Reconstruction quality', fontweight='bold')
    ax1.grid(axis='y', alpha=.3)

    bars2 = ax2.bar(names, times, color=cols, alpha=.85,
                     edgecolor='k', linewidth=.6)
    for b, v in zip(bars2, times):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height(),
                 f'{v:.1f}s', ha='center', va='bottom',
                 fontweight='bold', fontsize=10)
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Computation time', fontweight='bold')
    ax2.grid(axis='y', alpha=.3)

    plt.tight_layout()
    plt.savefig('bar_charts.png', dpi=200, bbox_inches='tight')
    plt.show()

    print("\n  All experiments completed.\n")


if __name__ == '__main__':
    main()