# ML-Accelerated Antenna Design Optimization
### Surrogate Modeling + Hybrid PSO for Patch Antenna Design

## What this project does

This project builds a complete pipeline that **replaces expensive EM simulation
evaluations inside a Particle Swarm Optimization (PSO) loop with a fast, accurate ML
surrogate model**, and uses SHAP to keep the surrogate's reasoning interpretable
rather than treating it as a black box.

Pipeline:

1. **`antenna_model.py`** — A physics-based microstrip patch antenna model
   (Balanis-style transmission-line equations) acts as the "ground truth" EM
   evaluator, computing resonant frequency, bandwidth, gain, and return loss from
   four design parameters: patch width `W`, patch length `L`, substrate height `h`,
   and dielectric constant `eps_r`. Realistic solver-style noise is injected so the
   regression task is non-trivial. In a real lab setting, this function would be
   swapped for a call into HFSS / CST / openEMS — nothing downstream changes.

2. **`generate_dataset.py`** — Samples 1,500 designs across a realistic 2-7 GHz
   class design space and evaluates each with the ground-truth model, producing the
   training dataset a surrogate would normally need hundreds of real EM runs to
   build.

3. **`surrogate_model.py`** — Trains XGBoost regressors that predict bandwidth,
   gain, and resonant frequency directly from `(W, L, h, eps_r)`, achieving
   **R² > 0.97 on held-out data for all three targets**. SHAP (TreeExplainer) is
   then used to rank which design parameters actually drive each performance
   metric.

4. **`pso_optimizer.py`** — A hybrid PSO implementation (decreasing inertia weight,
   cognitive + social terms) searches the design space to maximize bandwidth and
   gain while hitting a target resonant frequency (2.45 GHz ISM band). It can run
   against either the direct physics evaluator or the trained ML surrogate.

5. **`run_experiment.py`** — Runs the full pipeline end to end and produces all
   plots and the summary report below.

## Results

| Target | R² (held-out) | MAE |
|---|---|---|
| Bandwidth (%) | 0.976 | 0.19 |
| Gain (dBi) | 0.985 | 0.10 |
| Resonant frequency (GHz) | 0.996 | 0.05 |

**PSO speed comparison** (1,000 evaluations, target = 2.45 GHz):

| Evaluator | Wall-clock time | Notes |
|---|---|---|
| Direct physics/EM-style | ~50 sec | Assumes 0.05 s/evaluation, a conservative stand-in for real EM solver cost |
| XGBoost surrogate | ~0.9 sec | **~55x speedup** |

The surrogate-found optimum was cross-validated against the true physics model and
matched closely (resonant frequency within ~0.03 GHz of target, bandwidth/gain
within normal solver noise tolerance) — confirming the surrogate isn't just fast,
it's finding genuinely good designs.

**SHAP findings:** bandwidth is driven primarily by patch length and substrate
height; gain is driven primarily by dielectric constant. These rankings are
consistent with antenna theory (longer patches and thicker low-permittivity
substrates broaden impedance bandwidth) and demonstrate that the surrogate hasn't
just memorized noise — it has recovered physically sensible relationships.

See `EXPERIMENT_REPORT.txt` for the full numeric run, and `plot_*.png` for
convergence curves, surrogate accuracy scatter plots, and SHAP importance charts.

## Why this project

This was built specifically to connect two threads of prior work:

- **PSO-based antenna optimization** — directly in line with published hybrid-PSO
  patch and inverted-F antenna design work (gain/bandwidth optimization via hybrid
  Particle Swarm Optimization, and bandwidth improvement via dynamic hybrid binary
  PSO).
- **Tree-based ML classification/regression with SHAP explainability** — the same
  approach (XGBoost + Random Forest + Extra Trees + SHAP) used in a prior
  DNS-over-QUIC traffic fingerprinting project (90-95% accuracy), here repointed at
  RF design data instead of network traffic.

The result is a working demonstration of **surrogate-assisted PSO for antenna
design** — a methodology applicable to any lab running PSO-driven EM design
searches where each true simulation is expensive.

## How to extend with a real EM solver

Replace the body of `simulate_performance()` in `antenna_model.py` with a call into
your EM solver of choice (HFSS scripting API, CST VBA/Python interface, or the
open-source `openEMS` FDTD engine). Everything else — dataset generation, surrogate
training, SHAP analysis, and the PSO optimizer — works unchanged, since they only
depend on the `(W, L, h, eps_r) -> {bandwidth, gain, resonant_freq}` interface.

## Running it

```bash
pip install xgboost shap scikit-learn matplotlib scipy numpy pandas joblib
python run_experiment.py
```

This regenerates the dataset, retrains the surrogates, reruns both PSO variants,
and writes all plots + `EXPERIMENT_REPORT.txt` to the project directory.

## Files

```
antenna_model.py          Physics-based EM-style ground-truth evaluator
generate_dataset.py        Design-space sampling and dataset construction
surrogate_model.py         XGBoost training + SHAP explainability
pso_optimizer.py            Hybrid PSO (physics and surrogate evaluation modes)
run_experiment.py            End-to-end pipeline + plot/report generation
antenna_dataset.csv          Generated training dataset (1,500 designs)
surrogate_*.joblib            Trained XGBoost models (one per target)
plot_pso_convergence.png      PSO convergence: physics vs. surrogate
plot_surrogate_accuracy.png    Predicted vs. true performance scatter plots
plot_shap_importance.png        SHAP feature importance for bandwidth and gain
EXPERIMENT_REPORT.txt              Full numeric results from the latest run
```

## Notes on the physics model

The closed-form equations used here (transmission-line model, Balanis-style
bandwidth/directivity approximations) are standard textbook approximations, not a
replacement for full-wave EM simulation. They are accurate enough to produce a
physically sensible, non-trivial design space for demonstrating the surrogate +
PSO methodology, but should not be treated as publication-grade EM results. The
honest framing of this project is: **a working ML/optimization pipeline, validated
on physics-plausible synthetic data, ready to be repointed at a real EM solver.**
