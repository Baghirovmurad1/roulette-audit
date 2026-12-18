"""Reproduce v2 and v3 design checks. Run from a terminal, e.g. python tests/study.py --part v3."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze as a
import diagnostics as d

K = 37


def validate_scan(pair):
    n, width = pair
    powers, false = [], []
    for j in range(10):
        def scores(m, probs, tag):
            rng = np.random.default_rng([638221, n, width, j, tag])
            return d.simulated((n, probs), [d.scan_scores], m, rng)[:, 0]
        null = [1 / K] * K
        ref = scores(9999, null, 0)
        powers.append(d.power(ref, scores(5000, d.alternative(K, width, .04), 1), .05)["estimate"])
        false.append(d.power(ref, scores(5000, null, 2), .05)["estimate"])
    half = stats.t.ppf(.975, 9) * np.std(powers, ddof=1) / np.sqrt(10)
    mean = np.mean(powers)
    return dict(width=width, n=n, power=mean, ci=[mean - half, mean + half], false_alarm=np.mean(false))


def validate_tost():
    grid = np.arange(100, 155001, 100)
    for margin in (.25, .5, 1.):
        low, high = d.acceptance(grid, K, margin, .05)
        bound = 1 - K * (stats.binom.cdf(low - 1, grid, 1 / K) + stats.binom.sf(high, grid, 1 / K))
        for target in (.8, .9):
            idx = np.flatnonzero(bound >= target)[0]
            n = int(grid[idx])
            rng = np.random.default_rng([41293, int(100 * margin), n])
            hist = rng.multinomial(n, [1 / K] * K, size=30000)
            hits = int(((hist.max(1) <= high[idx]) & (hist.min(1) >= low[idx])).sum())
            yield dict(margin_pp=margin, target=target, n=n, counts=[int(low[idx]), int(high[idx])],
                       lower_bound=bound[idx], power=hits / 30000, ci=d.interval(hits, 30000, .05))


def validate_monitor():
    cfg = d.calibrate_cusum(5 / K, .20, 1000)
    yield dict(**cfg, null_alarm_by_1000=d.alarm_probability(cfg, 5 / K, 1000))
    for probability in (5 / K, .20):
        rng = np.random.default_rng(790701)
        state = np.zeros(20000, dtype=int)
        n, times = 0, []
        while len(state):
            n += 1
            state = np.maximum(state + np.where(rng.random(len(state)) < probability,
                                                cfg["up"], -cfg["down"]), 0)
            passed = state >= cfg["threshold"]
            times.extend([n] * int(passed.sum()))
            state = state[~passed]
        yield dict(p=probability, mean=np.mean(times), se=stats.sem(times),
                   alarm_by_1000=np.mean(np.array(times) <= 1000))


def null_batch(item):
    n, batch = item
    a.load_stats()
    cfg = a.options(["--mode", "standard", "--profile", "eu", "--spins", "1", "--draws", "599",
                     "--tests", "freq,sector,repeat,shift"])
    rng = np.random.default_rng([112319, n, batch])
    raw = stable = 0
    for i in range(100):
        cfg.seed = n * 10000 + batch * 100 + i
        g = {"values": list(rng.choice(d.EU, n)), "metadata": {}, "order": "as_supplied"}
        tests = a.audit([g], "eu", cfg)["segments"][0]["tests"]
        raw += int(any(r["reject_adjusted"] for r in tests))
        stable += int(any(r["decision"] == "signal" for r in tests))
    return n, raw, stable


def null_v3_batch(item):
    n, batch, draws = item
    a.load_stats()
    cfg = a.options(["--mode", "standard", "--profile", "eu", "--spins", "1", "--draws", str(draws),
                     "--freq-profile", "compact", "--order-profile", "extended", "--adjust", "minp"])
    rng = np.random.default_rng([319901, n, batch])
    raw = stable = 0
    for i in range(50):
        cfg.seed = 500000 + n * 1000 + batch * 100 + i
        g = {"values": list(rng.choice(d.EU, n)), "metadata": {}, "order": "as_supplied"}
        tests = a.audit([g], "eu", cfg)["segments"][0]["tests"]
        raw += int(any(r["reject_adjusted"] for r in tests))
        stable += int(any(r["decision"] == "signal" for r in tests))
    return n, raw, stable


def validate_sequential():
    a.load_stats()
    rng = np.random.default_rng(812345)
    for case in ("uniform", "stationary_arc5", "late_shift_600"):
        ep_hits = ed_hits = cp_hits = 0
        trials = 100
        cfg = a.options(["--mode", "standard", "--profile", "eu", "--spins", "0",
                         "--eprocess", "--edetector", "--changepoint",
                         "--e-family", "combined", "--arl", "2000"])
        p_arc = d.alternative(K, 5, 0.05)
        for _ in range(trials):
            if case == "uniform":
                seq = list(rng.choice(d.EU, size=1000))
            elif case == "stationary_arc5":
                seq = list(rng.choice(d.EU, size=1000, p=p_arc))
            else:
                seq = list(rng.choice(d.EU, size=600)) + list(rng.choice(d.EU, size=400, p=d.alternative(K, 5, 0.06)))
            ep_hits += int(d.eprocess(seq, K, cfg)["alarm_triggered"])
            ed_hits += int(d.edetector(seq, K, cfg)["alarm_triggered"])
            cp_hits += int(d.changepoint(seq, K, cfg)["single_split_log_bf10"] > 3.0)
        yield dict(part="sequential", case=case, trials=trials,
                   eprocess_rate=ep_hits / trials, edetector_rate=ed_hits / trials,
                   changepoint_bf_gt3_rate=cp_hits / trials)


def validate_circular():
    a.load_stats()
    rng = np.random.default_rng(445566)
    theta = 2.0 * math.pi * np.arange(K, dtype=np.float64) / K
    cfg = a.options(["--mode", "standard", "--profile", "eu", "--spins", "0",
                     "--circular-model", "--circular-order", "4", "--holdout-frac", "0.2"])
    for case, probs in (
        ("uniform", np.full(K, 1.0 / K)),
        ("harmonic1", np.exp(0.45 * np.cos(theta)) / np.exp(0.45 * np.cos(theta)).sum()),
        ("harmonic4", np.exp(0.45 * np.cos(4 * theta)) / np.exp(0.45 * np.cos(4 * theta)).sum()),
    ):
        beats_uni = beats_emp = 0
        orders = {}
        trials = 40
        for _ in range(trials):
            seq = list(rng.choice(d.EU, size=1200, p=probs))
            val = d.circular_model(seq, a.pockets("eu"), cfg, ordered=True)["chronological_validation"]
            beats_uni += int(val["paired_log_loss_vs_uniform"]["improves"])
            beats_emp += int(val["paired_log_loss_vs_empirical"]["improves"])
            o = str(val["selected_order"])
            orders[o] = orders.get(o, 0) + 1
        yield dict(part="circular", case=case, trials=trials,
                   beats_uniform_rate=beats_uni / trials, beats_empirical_rate=beats_emp / trials,
                   selected_orders=orders)


def validate_frey():
    """Exact comparison of marginal binomial TOST vs Frey (2012) rectangular multinomial test."""
    a.load_stats()
    for margin_pp, sizes in ((0.5, (14000, 16000, 18000, 20000, 21100)),
                             (1.0, (3000, 4000, 5000, 5500))):
        for n in sizes:
            ml, mh = d.acceptance(n, K, margin_pp, 0.05)
            ml, mh = int(ml), int(mh)
            marg_pow = d._rect_multinomial_prob(n, K, 1.0 / K, ml, mh) if ml <= mh else 0.0
            marg_size = d._frey_boundary_size(n, K, margin_pp, ml, mh)[0] if ml <= mh else 0.0
            fl, fh, f_size = d.frey_acceptance(n, K, margin_pp, 0.05)
            frey_pow = d._rect_multinomial_prob(n, K, 1.0 / K, fl, fh) if fl <= fh else 0.0
            yield dict(
                part="frey",
                n=n,
                margin_pp=margin_pp,
                marginal_box=[ml, mh] if ml <= mh else None,
                marginal_boundary_size=marg_size,
                marginal_exact_power=marg_pow,
                frey_box=[fl, fh] if fl <= fh else None,
                frey_boundary_size=f_size,
                frey_exact_power=frey_pow,
                power_gain_pp=100.0 * (frey_pow - marg_pow),
            )


def generator_batch(item):
    import generators as gen
    name, n, draws, trials, base_seed = item
    freq_hits = order_hits = ep_hits = ed_hits = cp_hits = circ_hits = 0
    for i in range(trials):
        res = gen.evaluate_generator(name, n=n, draws=draws, seed=base_seed + i)
        freq_hits += int(bool(res["freq_signals"]))
        order_hits += int(bool(res["order_signals"]))
        ep_hits += int(res["eprocess_alarm"] is not None)
        ed_hits += int(res["edetector_alarm"] is not None)
        cp_hits += int(res["changepoint_log_bf10"] > 3.0)
        circ_hits += int(res["circular_beats_uniform"])
    return dict(
        part="generators",
        generator=name,
        kind=gen.SPECS[name]["kind"],
        n=n,
        trials=trials,
        draws=draws,
        rates={
            "freq_compact": freq_hits / trials,
            "order_extended": order_hits / trials,
            "eprocess_combined": ep_hits / trials,
            "edetector_combined": ed_hits / trials,
            "changepoint_log_bf_gt_3": cp_hits / trials,
            "circular_beats_uniform": circ_hits / trials,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=("scan", "tost", "monitor", "null", "null_v3",
                                      "sequential", "circular", "frey", "generators", "v3", "all"),
                   default="all")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--draws", type=int, default=599)
    args = p.parse_args()

    def show(record):
        print(json.dumps(record, allow_nan=False), flush=True)

    if args.part in ("tost", "all"):
        for t in validate_tost():
            show(t)
    if args.part in ("monitor", "all"):
        for row in validate_monitor():
            show(row)
    if args.part in ("sequential", "v3", "all"):
        for row in validate_sequential():
            show(row)
    if args.part in ("circular", "v3", "all"):
        for row in validate_circular():
            show(row)
    if args.part in ("frey", "v3", "all"):
        for row in validate_frey():
            show(row)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.part in ("null_v3", "v3", "all"):
            for n in (80, 1000):
                records = list(pool.map(null_v3_batch, [(n, b, args.draws) for b in range(6)]))
                count = sum(x[1] for x in records)
                show(dict(part="null_v3", n=n, trials=300, any_adjusted=count,
                          ci=d.interval(count, 300, .05), any_resolved=sum(x[2] for x in records)))
        if args.part in ("generators", "v3", "all"):
            import generators as gen
            jobs = [(name, 1200, args.draws, 25, 970000 + idx * 1000)
                    for idx, name in enumerate(gen.BENCHMARK_GENERATORS)]
            for out in pool.map(generator_batch, jobs):
                show(out)
        if args.part in ("scan", "all"):
            for out in pool.map(validate_scan, [(900, 3), (1100, 3), (500, 5), (600, 5), (1000, 5),
                                                (300, 7), (400, 7), (200, 9), (250, 9), (300, 9)]):
                show(out)
        if args.part in ("null", "all"):
            for n in (80, 1000):
                records = list(pool.map(null_batch, [(n, b) for b in range(10)]))
                count = sum(x[1] for x in records)
                show(dict(n=n, trials=1000, any_adjusted=count, ci=d.interval(count, 1000, .05),
                          any_resolved=sum(x[2] for x in records)))


if __name__ == "__main__":
    main()
