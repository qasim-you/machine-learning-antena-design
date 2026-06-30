"""
pso_optimizer.py

Hybrid Particle Swarm Optimization for patch antenna design -- directly mirrors the
optimization approach used in published antenna-design PSO work (e.g. concurrent
gain/bandwidth improvement of patch antennas, bandwidth improvement of inverted-F
antennas via dynamic hybrid binary PSO).

Objective: maximize a weighted combination of bandwidth and gain, while penalizing
deviation of the resonant frequency from a target (e.g. 2.45 GHz ISM band), subject
to box constraints on (W, L, h, eps_r).

Supports two evaluation back-ends, selected by `mode`:
    "physics"   -> calls the EM-style ground-truth simulator directly (slow, exact)
    "surrogate" -> calls the trained XGBoost surrogate models (fast, approximate)

This is the core contribution of the project: showing that an ML surrogate can
replace expensive EM evaluations inside a PSO loop with minimal loss in solution
quality, while cutting optimization wall-clock time dramatically -- the same
trade-off that matters in real antenna design workflows where each EM simulation
can take minutes and PSO needs hundreds of evaluations per run.
"""

import time
import numpy as np
import pandas as pd
import joblib

from antenna_model import simulate_performance
from generate_dataset import BOUNDS

FEATURES = ["W", "L", "h", "eps_r"]


class SurrogateEvaluator:
    def __init__(self, model_dir: str = "."):
        self.models = {
            "bandwidth_pct": joblib.load(f"{model_dir}/surrogate_bandwidth_pct.joblib"),
            "gain_dbi": joblib.load(f"{model_dir}/surrogate_gain_dbi.joblib"),
            "resonant_freq_ghz": joblib.load(f"{model_dir}/surrogate_resonant_freq_ghz.joblib"),
        }

    def __call__(self, W, L, h, eps_r):
        # Use raw numpy array (not a fresh DataFrame) to avoid pandas construction
        # overhead on every single-row prediction call -- this is how the surrogate
        # would actually be queried inside a tight PSO inner loop.
        x = np.array([[W, L, h, eps_r]])
        return {
            "bandwidth_pct": float(self.models["bandwidth_pct"].predict(x)[0]),
            "gain_dbi": float(self.models["gain_dbi"].predict(x)[0]),
            "resonant_freq_ghz": float(self.models["resonant_freq_ghz"].predict(x)[0]),
        }


class PhysicsEvaluator:
    """
    Ground-truth evaluator. `em_sim_cost_sec` is an explicit, documented stand-in for
    the per-design runtime of a real EM solver (HFSS / CST / openEMS). Published
    benchmarks for single-frequency-point patch antenna simulations on this kind of
    design space commonly fall in the 0.5-5+ second range per run on a workstation
    (longer for full 3D full-wave sweeps); we use a conservative 0.05s/eval default
    here purely so a full 1000-evaluation PSO run completes quickly for a portfolio
    demo, while still making the relative cost of "real" EM evaluation visible. Set
    em_sim_cost_sec=0 to compare raw closed-form-vs-surrogate compute cost only.
    """

    def __init__(self, seed=0, em_sim_cost_sec: float = 0.05):
        self.rng = np.random.default_rng(seed)
        self.em_sim_cost_sec = em_sim_cost_sec

    def __call__(self, W, L, h, eps_r):
        if self.em_sim_cost_sec > 0:
            time.sleep(self.em_sim_cost_sec)
        return simulate_performance(W, L, h, eps_r, rng=self.rng)


def objective(perf: dict, target_freq_ghz: float = 2.45,
              w_bw: float = 1.0, w_gain: float = 1.0, w_freq: float = 8.0) -> float:
    """Higher is better. Penalize deviation from target resonant frequency heavily,
    since an antenna that doesn't resonate in-band is useless regardless of
    bandwidth/gain."""
    freq_penalty = abs(perf["resonant_freq_ghz"] - target_freq_ghz)
    score = w_bw * perf["bandwidth_pct"] + w_gain * perf["gain_dbi"] - w_freq * freq_penalty
    return score


def pso_optimize(evaluator, n_particles: int = 25, n_iterations: int = 40,
                  target_freq_ghz: float = 2.45, seed: int = 0, verbose: bool = False):
    rng = np.random.default_rng(seed)
    keys = list(BOUNDS.keys())
    lo = np.array([BOUNDS[k][0] for k in keys])
    hi = np.array([BOUNDS[k][1] for k in keys])
    dim = len(keys)

    # Standard PSO hyperparameters (inertia + cognitive + social, hybrid-style
    # decreasing inertia weight as used in the hybrid PSO antenna-design literature)
    w_max, w_min = 0.9, 0.4
    c1, c2 = 1.6, 1.6

    pos = lo + rng.uniform(size=(n_particles, dim)) * (hi - lo)
    vel = rng.uniform(-1, 1, size=(n_particles, dim)) * (hi - lo) * 0.1

    pbest_pos = pos.copy()
    pbest_score = np.full(n_particles, -np.inf)
    gbest_pos = None
    gbest_score = -np.inf

    history = []
    n_evals = 0
    t0 = time.time()

    def eval_particle(p):
        perf = evaluator(p[0], p[1], p[2], p[3])
        return objective(perf, target_freq_ghz=target_freq_ghz), perf

    for it in range(n_iterations):
        w_inertia = w_max - (w_max - w_min) * it / n_iterations
        for i in range(n_particles):
            score, perf = eval_particle(pos[i])
            n_evals += 1
            if score > pbest_score[i]:
                pbest_score[i] = score
                pbest_pos[i] = pos[i].copy()
            if score > gbest_score:
                gbest_score = score
                gbest_pos = pos[i].copy()
                gbest_perf = perf

        r1 = rng.uniform(size=(n_particles, dim))
        r2 = rng.uniform(size=(n_particles, dim))
        vel = (w_inertia * vel
               + c1 * r1 * (pbest_pos - pos)
               + c2 * r2 * (gbest_pos - pos))
        pos = pos + vel
        pos = np.clip(pos, lo, hi)

        history.append(gbest_score)
        if verbose and it % 5 == 0:
            print(f"  iter {it:3d}  best_score={gbest_score:.3f}")

    elapsed = time.time() - t0
    keys_dict = dict(zip(keys, gbest_pos))
    return {
        "best_design": keys_dict,
        "best_score": gbest_score,
        "best_perf": gbest_perf,
        "history": history,
        "n_evals": n_evals,
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    print("=== Running PSO with PHYSICS (ground-truth EM-style) evaluator ===")
    phys_eval = PhysicsEvaluator(seed=1)
    result_physics = pso_optimize(phys_eval, n_particles=25, n_iterations=40,
                                   target_freq_ghz=2.45, seed=1, verbose=True)
    print(f"\nBest design (physics): {result_physics['best_design']}")
    print(f"Performance: {result_physics['best_perf']}")
    print(f"Evals: {result_physics['n_evals']}  Time: {result_physics['elapsed_sec']:.4f}s")

    print("\n=== Running PSO with ML SURROGATE evaluator ===")
    surr_eval = SurrogateEvaluator(".")
    result_surrogate = pso_optimize(surr_eval, n_particles=25, n_iterations=40,
                                     target_freq_ghz=2.45, seed=1, verbose=True)
    print(f"\nBest design (surrogate): {result_surrogate['best_design']}")
    print(f"Predicted performance: {result_surrogate['best_perf']}")
    print(f"Evals: {result_surrogate['n_evals']}  Time: {result_surrogate['elapsed_sec']:.4f}s")

    # Cross-check: evaluate the surrogate-found design against the real physics model
    bd = result_surrogate["best_design"]
    true_perf = simulate_performance(bd["W"], bd["L"], bd["h"], bd["eps_r"],
                                      rng=np.random.default_rng(99))
    print(f"\nSurrogate-found design evaluated on TRUE physics model: {true_perf}")

    speedup = result_physics["elapsed_sec"] / max(result_surrogate["elapsed_sec"], 1e-9)
    print(f"\nSpeedup (physics time / surrogate time): {speedup:.1f}x")
