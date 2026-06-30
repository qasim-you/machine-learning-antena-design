"""
antenna_model.py

Physics-based microstrip patch antenna model (transmission-line model, Balanis-style
equations). This acts as the "ground truth" performance evaluator in place of a full
EM solver (HFSS / CST / openEMS). In a real lab setting, `simulate_performance()`
would be swapped for a call into an EM simulation engine -- the rest of the pipeline
(surrogate model, SHAP, PSO optimizer) does not need to change.

Design variables:
    W      : patch width  (m)
    L      : patch length (m)
    h      : substrate height (m)
    eps_r  : substrate relative permittivity (dimensionless)

Targets (computed at the design's natural resonant frequency):
    resonant_freq_ghz : resonant frequency (GHz)
    bandwidth_pct     : impedance bandwidth (%)
    gain_dbi          : peak gain (dBi)
    return_loss_db    : return loss magnitude at resonance (dB, more negative = better,
                         we report it as a positive "depth" for convenience)
"""

import numpy as np

C = 299_792_458.0  # speed of light, m/s


def effective_permittivity(eps_r: float, W: float, h: float) -> float:
    return (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 12 * h / W) ** -0.5


def length_extension(eps_reff: float, W: float, h: float) -> float:
    num = 0.412 * (eps_reff + 0.3) * (W / h + 0.264)
    den = (eps_reff - 0.258) * (W / h + 0.8)
    return h * (num / den)


def resonant_frequency(W: float, L: float, h: float, eps_r: float) -> float:
    """Returns resonant frequency in Hz for given patch geometry."""
    eps_reff = effective_permittivity(eps_r, W, h)
    dL = length_extension(eps_reff, W, h)
    L_eff = L + 2 * dL
    f0 = C / (2 * L_eff * np.sqrt(eps_reff))
    return f0


def design_patch_antenna(f0_ghz: float, eps_r: float, h: float) -> dict:
    """Forward design: given target frequency, permittivity, substrate height,
    compute the patch width/length using the standard transmission-line model."""
    f0 = f0_ghz * 1e9
    W = (C / (2 * f0)) * np.sqrt(2 / (eps_r + 1))
    eps_reff = effective_permittivity(eps_r, W, h)
    dL = length_extension(eps_reff, W, h)
    L = (C / (2 * f0 * np.sqrt(eps_reff))) - 2 * dL
    return {"W": W, "L": L, "h": h, "eps_r": eps_r, "eps_reff": eps_reff}


def simulate_performance(W: float, L: float, h: float, eps_r: float,
                          rng: np.random.Generator = None) -> dict:
    """
    'Ground truth' EM evaluator. Computes resonant frequency, fractional bandwidth,
    and gain from geometry using closed-form approximations, then injects small
    stochastic variation to emulate meshing/solver noise present in real EM
    simulations (so a regression surrogate has a non-trivial learning task).
    """
    if rng is None:
        rng = np.random.default_rng()

    eps_reff = effective_permittivity(eps_r, W, h)
    f0 = resonant_frequency(W, L, h, eps_r)
    f0_ghz = f0 / 1e9
    lam0 = C / f0

    # Empirical fractional bandwidth (Balanis approximation for thin probe-fed patch)
    # BW(%) ~ 3.77 * (eps_r - 1)/eps_r^2 * (h/lam0) * (W/L)
    bw_pct = 3.77 * ((eps_r - 1) / eps_r ** 2) * (h / lam0) * (W / L) * 100

    # Directivity / gain approximation: increases with electrical aperture size
    # (W*L / lam0^2, typically 0.02-0.3 for patches in this design space) and
    # decreases slightly with higher permittivity (more energy trapped in substrate)
    elec_area = (W * L) / (lam0 ** 2)
    gain_dbi = 4.0 + 18.0 * elec_area - 0.4 * (eps_r - 2.2)
    gain_dbi = np.clip(gain_dbi, 1.0, 13.0)

    # Return loss depth, loosely correlated with how well-matched the patch is
    # (best near a "sweet spot" h/lam0 ratio -- creates a non-trivial optimization surface)
    h_over_lam = h / lam0
    sweet_spot = 0.02
    match_quality = np.exp(-((h_over_lam - sweet_spot) ** 2) / (2 * 0.01 ** 2))
    return_loss_db = 8 + 17 * match_quality

    # Inject solver-like noise (~2-3% relative noise, typical of mesh/convergence variance)
    bw_pct *= rng.normal(1.0, 0.03)
    gain_dbi *= rng.normal(1.0, 0.02)
    return_loss_db *= rng.normal(1.0, 0.03)
    f0_ghz *= rng.normal(1.0, 0.01)

    return {
        "resonant_freq_ghz": float(f0_ghz),
        "bandwidth_pct": float(max(bw_pct, 0.0)),
        "gain_dbi": float(gain_dbi),
        "return_loss_db": float(return_loss_db),
    }
