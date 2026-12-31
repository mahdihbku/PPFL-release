"""Committee security when the eligible population changes under the cooldown (Sec. VI, Fig. 10 settings).

Part 1: C_min and p recomputed for N_e = N - (users in cooldown), worst case (all T corrupted users eligible).
Part 2: the Fig. 10 simulations with fixed parameters and with C_min, p recomputed from the public N_e.

  python bench/cooldown_eligibility.py --timing results/20261020_role_timing_native_msm --out results/<dir>
"""
import argparse
import csv
import functools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import liveness  # noqa: E402
from ppfl import security as sec  # noqa: E402

N, T, TAU, SIGMA, E, RHO, P = 3000, 300, 2, 40, 4000, 0.10, 64811


@functools.lru_cache(None)
def params(n_e):
    c = sec.c_min_for_tau(SIGMA, T / n_e, TAU, E, horizon=80)
    return c, sec.choose_p(n_e, T, c, RHO)


def simulate(args):
    label, q, adv, K, seed, adaptive, timing_dir = args
    timing = liveness.Timing(Path(timing_dir), N, 20, P, 10e6, 1e9, 2.0)
    log = []
    c0, p0 = params(N)
    out = liveness.simulate(N, T / N, P, c0, p0, q, adv, K, 1000, 3, np.random.default_rng(1000 * seed + N), timing,
                            TAU, True, params=params if adaptive else None, eligible=log)
    ne = np.array(log)
    return dict(scenario=label, q=q, cooldown=K, seed=seed, adaptive=int(adaptive), min_N_e=int(ne.min()),
                mean_N_e=float(ne.mean()), frac_elections_below_2937=float((ne < 2937).mean()),
                max_C_min=max(params(int(n))[0] for n in set(ne.tolist())),
                failed_pct=100 * out["failed_rounds"] / out["rounds"], elections=out["elections"],
                small=out["small"], privacy_failures=out["privacy_failures"], time=out["time_per_round"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    c0, p0 = params(N)
    ne_min = min(n for n in range(2 * T, N + 1) if sec.c_min_for_tau(SIGMA, T / n, TAU, E, horizon=80) <= c0)
    print(f"C_min={c0} p={p0:.6f}; valid while N_e >= {ne_min} ({N - ne_min} in cooldown, T/N_e <= {T / ne_min:.5f})")
    exact = min(n for n in range(2 * T, N + 1) if E * sec.eps_exact_tau_p(n, T, p0, c0, TAU) <= 2.0 ** -SIGMA)
    print(f"same parameters, exact failure probability over E elections <= 2^-{SIGMA} while N_e >= {exact} ({N - exact} in cooldown)")
    rows = []
    for out_n in (0, 25, 50, N - ne_min, N - ne_min + 1, 100, 150, 260, 400, 600, 1000):
        ne = N - out_n
        c, p = params(ne)
        rows.append(dict(in_cooldown=out_n, N_e=ne, ratio=T / ne, C_min=c, p=p, EC=ne * p,
                         reelect_fixed=sec.binom_cdf_below(c0, ne - T, p0), log2_E_eps_fixed_bound=float(np.log2(E * sec.tail_tau_binom(c0, T / ne, TAU))),
                         log2_E_eps_fixed_exact=float(np.log2(E * sec.eps_exact_tau_p(ne, T, p0, c0, TAU)))))
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    with open(a.out / "parameters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    jobs = [("honest", q, False, 10, s, ad, a.timing) for q in (0.01, 0.02, 0.05, 0.1) for s in range(3) for ad in (False, True)]
    jobs += [("adversary", 0.01, True, K, s, ad, a.timing) for K in (0, 10, 100, 1000) for s in range(3) for ad in (False, True)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(simulate, jobs))
    with open(a.out / "simulations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, res[0]); w.writeheader(); w.writerows(res)
    import pandas as pd
    print(pd.DataFrame(res).groupby(["scenario", "q", "cooldown", "adaptive"]).agg(
        min_N_e=("min_N_e", "min"), mean_N_e=("mean_N_e", "mean"), below=("frac_elections_below_2937", "mean"),
        max_C_min=("max_C_min", "max"), failed_pct=("failed_pct", "mean"), small=("small", "mean"),
        priv=("privacy_failures", "sum"), time=("time", "mean")).round(3).to_string())
