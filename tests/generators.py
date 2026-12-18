"""Validation generators with documented statistical properties for v3 end-to-end checks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze as a
import diagnostics as d


SPECS = {
    "sha256_ctr": {
        "kind": "null",
        "deterministic": True,
        "description": "Deterministic SHA-256 CTR CSPRNG with exact rejection sampling (zero modulo bias)",
        "expected_signals": [],
    },
    "os_urandom": {
        "kind": "null",
        "deterministic": False,
        "description": "OS CSPRNG (os.urandom) with exact rejection sampling (zero modulo bias)",
        "expected_signals": [],
    },
    "pcg64_uniform": {
        "kind": "null",
        "deterministic": True,
        "description": "NumPy PCG64 uniform integer generator",
        "expected_signals": [],
    },
    "iid_modulo_bias_6bit": {
        "kind": "frequency",
        "deterministic": True,
        "description": "Independent 6-bit integers (0..63) reduced mod K: pure frequency bias, iid order",
        "expected_signals": ["freq"],
    },
    "defective_lcg_mod256": {
        "kind": "order_and_frequency",
        "deterministic": True,
        "description": "Short-period LCG s_{t+1} = (137*s_t + 187) mod 256 mapped via s mod K (period 256)",
        "expected_signals": ["lags", "mi"],
    },
    "physical_sector_bias": {
        "kind": "circular_stationary",
        "deterministic": True,
        "description": "Stationary elevated 5-pocket rim arc (p1=0.045/pocket, uniform remainder)",
        "expected_signals": ["sector", "harmonic1", "eprocess"],
    },
    "quad_harmonic_wheel": {
        "kind": "circular_multimodal",
        "deterministic": True,
        "description": "Stationary 4-modal rim distribution proportional to exp(0.45*cos(4*theta))",
        "expected_signals": ["harmonics", "circular_model"],
    },
    "late_regime_shift": {
        "kind": "changepoint",
        "deterministic": True,
        "description": "Uniform for first 60% of spins, then switches to a 5-pocket arc (p1=0.06/pocket)",
        "expected_signals": ["edetector", "changepoint"],
    },
    "lag2_periodic_coupler": {
        "kind": "order_lag2",
        "deterministic": True,
        "description": "Uniform marginal and zero lag-1 correlation; copies X_{t-2} with probability 0.18",
        "expected_signals": ["lags"],
    },
}

BENCHMARK_GENERATORS = tuple(name for name, spec in SPECS.items() if spec["deterministic"])


def _sha256_uniform_indices(n, k, seed):
    limit = (1 << 32) - ((1 << 32) % k)
    key = hashlib.sha256(f"roulette-v3-sha256-ctr:{seed}:{k}".encode("ascii")).digest()
    out = []
    counter = 0
    while len(out) < n:
        block = hashlib.sha256(key + counter.to_bytes(8, "big")).digest()
        counter += 1
        for val in struct.unpack(">8I", block):
            if val < limit:
                out.append(val % k)
                if len(out) == n:
                    break
    return out


def _os_urandom_indices(n, k):
    limit = (1 << 32) - ((1 << 32) % k)
    out = []
    while len(out) < n:
        need = max(64, n - len(out) + 16)
        raw = os.urandom(4 * need)
        for (val,) in struct.iter_unpack(">I", raw):
            if val < limit:
                out.append(val % k)
                if len(out) == n:
                    break
    return out


def generate(name, n, seed=20261218, profile="eu"):
    """Generate n canonical spin labels from a documented validation generator."""
    if name not in SPECS:
        raise ValueError(f"Unknown generator {name!r}")
    if n < 1:
        raise ValueError("n must be positive")
    wheel = d.rim(len(a.pockets(profile)))
    k = len(wheel)
    if name == "sha256_ctr":
        return [wheel[i] for i in _sha256_uniform_indices(n, k, seed)]
    if name == "os_urandom":
        return [wheel[i] for i in _os_urandom_indices(n, k)]
    rng = np.random.default_rng(seed)
    if name == "pcg64_uniform":
        return [wheel[int(i)] for i in rng.integers(0, k, size=n)]
    if name == "iid_modulo_bias_6bit":
        return [wheel[int(u) % k] for u in rng.integers(0, 64, size=n)]
    if name == "defective_lcg_mod256":
        state = int(seed) & 0xFF
        seq = []
        for _ in range(n):
            state = (137 * state + 187) & 0xFF
            seq.append(wheel[state % k])
        return seq
    if name == "physical_sector_bias":
        probs = d.alternative(k, 5, 0.045)
        return list(rng.choice(wheel, size=n, p=probs))
    if name == "quad_harmonic_wheel":
        theta = 2.0 * math.pi * np.arange(k, dtype=np.float64) / k
        probs = np.exp(0.45 * np.cos(4.0 * theta))
        probs /= probs.sum()
        return list(rng.choice(wheel, size=n, p=probs))
    if name == "late_regime_shift":
        cut = int(0.6 * n)
        p2 = d.alternative(k, 5, 0.06)
        return list(rng.choice(wheel, size=cut)) + list(rng.choice(wheel, size=n - cut, p=p2))
    if name == "lag2_periodic_coupler":
        idx = rng.integers(0, k, size=n)
        for t in range(2, n):
            if rng.random() < 0.18:
                idx[t] = idx[t - 2]
        return [wheel[int(i)] for i in idx]
    raise AssertionError(f"Unhandled generator {name!r}")


def evaluate_generator(name, n=1200, draws=599, seed=20261218, profile="eu"):
    """Run full v3 diagnostic suite on one generator and return compact detector verdicts."""
    a.load_stats()
    seq = generate(name, n, seed=seed, profile=profile)
    cfg = a.options([
        "--mode", "standard", "--profile", profile, "--spins", "0",
        "--freq-profile", "compact", "--order-profile", "extended", "--adjust", "minp",
        "--eprocess", "--edetector", "--changepoint", "--circular-model",
        "--e-family", "combined", "--arl", "2000",
        "--draws", str(draws), "--seed", str(seed),
    ])
    group = {"values": seq, "metadata": {"source_id": f"generator:{name}"}, "order": "as_supplied"}
    seg = a.audit([group], profile, cfg)["segments"][0]
    tests = {t["test"]: t for t in seg["tests"]}
    cp = seg["changepoint"]
    cm_val = seg["circular_model"]["chronological_validation"]
    return {
        "generator": name,
        "kind": SPECS[name]["kind"],
        "n": n,
        "profile": profile,
        "seed": seed,
        "freq_signals": [t for t in a.FREQ_PROFILES["compact"] if tests[t]["reject_adjusted"]],
        "order_signals": [t for t in a.ORDER_PROFILES["extended"] if tests[t]["reject_adjusted"]],
        "eprocess_alarm": seg["eprocess"]["first_alarm_spin_in_segment"],
        "edetector_alarm": seg["edetector"]["first_alarm_spin_in_segment"],
        "changepoint_log_bf10": cp["single_split_log_bf10"],
        "changepoint_map_split": cp["exploratory_map_split_after"],
        "circular_beats_uniform": bool(cm_val.get("paired_log_loss_vs_uniform", {}).get("improves", False)),
        "circular_selected_order": cm_val.get("selected_order"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("eu", "us", "fr"), default="eu")
    p.add_argument("--n", type=int, default=1200)
    p.add_argument("--draws", type=int, default=599)
    p.add_argument("--seed", type=int, default=20261218)
    args = p.parse_args()
    for name in BENCHMARK_GENERATORS:
        print(json.dumps(evaluate_generator(name, n=args.n, draws=args.draws, seed=args.seed, profile=args.profile),
                         allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
