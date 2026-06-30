"""
generate_dataset.py

Samples the antenna design space (W, L, h, eps_r) and evaluates each design with the
physics-based "ground truth" simulator. This emulates the dataset you would build by
running hundreds/thousands of EM simulations (HFSS/CST) -- expensive in real life,
which is exactly why a fast ML surrogate is valuable for PSO-driven design search.
"""

import numpy as np
import pandas as pd
from antenna_model import simulate_performance

RNG = np.random.default_rng(42)

# Realistic design-space bounds for a 2.4 GHz - 6 GHz class probe-fed patch antenna
BOUNDS = {
    "W": (0.015, 0.045),       # patch width, meters (15-45 mm)
    "L": (0.012, 0.040),       # patch length, meters (12-40 mm)
    "h": (0.0008, 0.0035),     # substrate height, meters (0.8-3.5 mm)
    "eps_r": (2.2, 6.0),       # substrate dielectric constant (common PCB substrates)
}


def sample_design_space(n_samples: int, rng=RNG) -> pd.DataFrame:
    # Latin hypercube-style stratified sampling for better space coverage than pure random
    data = {}
    for key, (lo, hi) in BOUNDS.items():
        edges = np.linspace(0, 1, n_samples + 1)
        u = rng.uniform(edges[:-1], edges[1:])
        rng.shuffle(u)
        data[key] = lo + u * (hi - lo)
    return pd.DataFrame(data)


def build_dataset(n_samples: int = 1500) -> pd.DataFrame:
    designs = sample_design_space(n_samples)
    rows = []
    for _, row in designs.iterrows():
        perf = simulate_performance(row["W"], row["L"], row["h"], row["eps_r"], rng=RNG)
        rows.append({**row.to_dict(), **perf})
    df = pd.DataFrame(rows)
    # Keep only physically sensible resonances (1-10 GHz) and finite bandwidth
    df = df[(df["resonant_freq_ghz"] > 1) & (df["resonant_freq_ghz"] < 10)]
    df = df[df["bandwidth_pct"] < 50]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = build_dataset(1500)
    df.to_csv("antenna_dataset.csv", index=False)
    print(f"Generated {len(df)} valid antenna designs")
    print(df.describe())
