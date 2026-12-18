"""Statistical primitives for offline diagnostics. Loaded only outside QUICK and RECONCILE."""
import math

import numpy as np
from scipy import optimize, sparse, special, stats
from scipy.sparse.linalg import spsolve

EU = tuple("0 32 15 19 4 21 2 25 17 34 6 27 13 36 11 30 8 23 10 5 24 16 33 1 20 14 31 9 22 18 29 7 28 12 35 3 26".split())
US = tuple("0 28 9 26 30 11 7 20 32 17 5 22 34 15 3 24 36 13 1 00 27 10 25 29 12 8 19 31 18 6 21 33 16 4 23 35 14 2".split())
WIDTHS = (3, 5, 7, 9)
HARMONIC_ORDERS = (1, 2, 3, 4)


def rim(k):
    if k not in (37, 38):
        raise ValueError("Only standard single and double zero layouts are supported")
    return EU if k == 37 else US


def arc(wheel, start, width):
    i = wheel.index(start)
    return (wheel + wheel)[i:i + width]


def alternative(k, width, prob):
    """Inputs and outputs of the simulated spatial tests are always in rim order."""
    if not 1 / k < prob <= 1 / width or (width > 1 and prob * width >= 1):
        raise ValueError("An elevated per-pocket probability must leave positive mass outside the arc")
    return [prob] * width + [(1 - prob * width) / (k - width)] * (k - width)


def noncentrality(n, k, width, prob):
    return n * width * (k * prob - 1) ** 2 / (k - width)


def divergence(counts, lam):
    """Cressie-Read family for uniform expected counts. Continuous limit at zeros."""
    x = np.asarray(counts, dtype=np.float64)
    if not -1 < lam <= 2:
        raise ValueError("Supported lambda range is (-1, 2]")
    e = x.sum(axis=-1, keepdims=True) / x.shape[-1]
    if lam == 1:
        return np.round(np.sum((x - e) ** 2 / e, axis=-1), 10)
    if lam == -.5:
        return np.round(4 * np.sum((np.sqrt(x) - np.sqrt(e)) ** 2, axis=-1), 10)
    log_ratio = np.log(np.where(x > 0, x / e, 1.0))
    if lam == 0:
        terms = 2 * x * log_ratio
    elif lam < -.9:
        terms = np.where(x > 0, e * np.expm1((lam + 1) * log_ratio), -e)
        terms *= 2 / (lam * (lam + 1))
    else:
        terms = (2 / (lam + 1)) * x * (np.expm1(lam * log_ratio) / lam)
    return np.round(np.maximum(0, np.sort(terms, axis=-1).sum(axis=-1)), 10)


def _binomial_llr(c, n, w, k):
    """Exact binomial log-likelihood ratio for window count c out of n against p0 = w/k."""
    outside = n - c
    t1 = np.where(c > 0, c * np.log(np.maximum(c, 1) * k / (n * w)), 0.0)
    t2 = np.where(outside > 0, outside * np.log(np.maximum(outside, 1) * k / (n * (k - w))), 0.0)
    return np.maximum(0.0, t1 + t2)


def scan_scores(counts, detail=False, side="excess"):
    """Binomial likelihood ratio maximized over all starts and widths (excess or two-sided)."""
    x = np.atleast_2d(counts).astype(np.int64, copy=False)
    rows, k = x.shape
    n = x.sum(axis=1)
    wrap = np.concatenate((np.zeros((rows, 1), np.int64), x, x[:, :max(WIDTHS) - 1]), axis=1)
    cs = wrap.cumsum(axis=1)
    best = np.full(rows, -1.)
    location = None
    for w in WIDTHS:
        windows = cs[:, w:w + k] - cs[:, :k]
        c_max = windows.max(axis=1)
        lr_hi = _binomial_llr(c_max, n, w, k)
        lr_hi = np.round(np.where(c_max * k > n * w, lr_hi, 0.0), 10)
        if side == "both":
            c_min = windows.min(axis=1)
            lr_lo = _binomial_llr(c_min, n, w, k)
            lr_lo = np.round(np.where(c_min * k < n * w, lr_lo, 0.0), 10)
            use_lo = lr_lo > lr_hi
            lr = np.maximum(lr_hi, lr_lo)
            if detail and lr[0] > best[0]:
                if use_lo[0]:
                    location = w, int(windows[0].argmin()), int(c_min[0]), "deficit"
                else:
                    location = w, int(windows[0].argmax()), int(c_max[0]), "excess"
        else:
            lr = lr_hi
            if detail and lr[0] > best[0]:
                location = w, int(windows[0].argmax()), int(c_max[0]), "excess"
        best = np.maximum(best, lr)
    return (best, location) if detail else best


def sector_scan(counts, labels, side="excess"):
    wheel = rim(len(labels))
    lookup = dict(zip(labels, counts))
    scores, (w, i, count, direction) = scan_scores([lookup[x] for x in wheel], detail=True, side=side)
    n = sum(counts)
    return {"test": "sector", "side": side, "direction": direction, "llr": float(scores[0]),
            "windows": len(wheel) * len(WIDTHS), "widths": list(WIDTHS),
            "exploratory_arc": list(arc(wheel, wheel[i], w)),
            "hits": count, "expected": n * w / len(labels),
            "delta_pp": 100 * (count / n - w / len(labels))}


def _arc_mask(labels, start, width):
    """Boolean rim-order mask for one pre-specified arc."""
    wheel = rim(len(labels))
    chosen = set(arc(wheel, start, width))
    return np.array([p in chosen for p in wheel])


def arc_scores(counts, mask, side="excess"):
    """Binomial LLR for a fixed arc; zero on the unused side."""
    x = np.atleast_2d(counts).astype(np.int64, copy=False)
    n, k = x.sum(axis=1), x.shape[1]
    w = int(mask.sum())
    c = x[:, mask].sum(axis=1)
    hi = np.round(np.where(c * k > n * w, _binomial_llr(c, n, w, k), 0.0), 10)
    if side == "both":
        lo = np.round(np.where(c * k < n * w, _binomial_llr(c, n, w, k), 0.0), 10)
        return np.maximum(hi, lo)
    return hi


def arc_test(counts, labels, args, side="excess"):
    """One pre-specified arc: a single degree of freedom, far cheaper than the scan."""
    wheel = rim(len(labels))
    chosen = arc(wheel, args.arc_start, args.width)
    mask = _arc_mask(labels, args.arc_start, args.width)
    lookup = dict(zip(labels, counts))
    n, k = sum(counts), len(labels)
    c = int(sum(lookup[p] for p in chosen))
    scores = arc_scores([lookup[x] for x in wheel], mask, side=side)
    return {"test": "arc", "side": side,
            "direction": "deficit" if c * k < n * args.width else "excess",
            "llr": float(scores[0]), "arc_start": args.arc_start,
            "arc_width": args.width, "arc_pockets": list(chosen),
            "exploratory_arc": False, "hits": c,
            "expected": n * args.width / k,
            "delta_pp": 100 * (c / n - args.width / k)}


def max_pocket_scores(counts, detail=False):
    """Maximum two-sided binomial LLR over all individual pockets (width=1 scan)."""
    x = np.atleast_2d(counts).astype(np.int64, copy=False)
    rows, k = x.shape
    n = x.sum(axis=1)
    c_max = x.max(axis=1)
    c_min = x.min(axis=1)
    lr_hi = np.round(np.where(c_max * k > n, _binomial_llr(c_max, n, 1, k), 0.0), 10)
    lr_lo = np.round(np.where(c_min * k < n, _binomial_llr(c_min, n, 1, k), 0.0), 10)
    best = np.maximum(lr_hi, lr_lo)
    if not detail:
        return best
    if lr_lo[0] > lr_hi[0]:
        idx = int(x[0].argmin())
        return best, (idx, int(c_min[0]), "deficit")
    idx = int(x[0].argmax())
    return best, (idx, int(c_max[0]), "excess")


def max_pocket_test(counts, labels):
    scores, (idx, count, direction) = max_pocket_scores(counts, detail=True)
    n, k = sum(counts), len(labels)
    return {"test": "max_pocket", "direction": direction, "llr": float(scores[0]),
            "exploratory_pocket": labels[idx], "hits": count, "expected": n / k,
            "delta_pp": 100 * (count / n - 1 / k)}


def _harmonic_matrix(k, orders=HARMONIC_ORDERS):
    theta = 2.0 * math.pi * np.arange(k, dtype=np.float64) / k
    cos_m = np.vstack([np.cos(m * theta) for m in orders])
    sin_m = np.vstack([np.sin(m * theta) for m in orders])
    return cos_m, sin_m


def harmonic_powers(counts, orders=HARMONIC_ORDERS):
    """Circular Rayleigh/Fourier power (2/n) * |sum x_j exp(i m theta_j)|^2 in rim order."""
    x = np.atleast_2d(counts).astype(np.float64, copy=False)
    n = x.sum(axis=1, keepdims=True)
    cos_m, sin_m = _harmonic_matrix(x.shape[1], orders)
    c = x @ cos_m.T
    s = x @ sin_m.T
    return np.round((2.0 / np.maximum(n, 1.0)) * (c * c + s * s), 10)


def harmonic1_scores(counts):
    return harmonic_powers(counts, orders=(1,))[:, 0]


def harmonics_scores(counts):
    return harmonic_powers(counts, orders=HARMONIC_ORDERS).max(axis=1)


def harmonic_test(counts, labels, orders=HARMONIC_ORDERS, name="harmonics"):
    wheel = rim(len(labels))
    lookup = dict(zip(labels, counts))
    rim_counts = np.asarray([[lookup[x] for x in wheel]], dtype=np.float64)
    powers = harmonic_powers(rim_counts, orders=orders)[0]
    cos_m, sin_m = _harmonic_matrix(len(wheel), orders)
    c = (rim_counts @ cos_m.T)[0]
    s = (rim_counts @ sin_m.T)[0]
    best_i = int(np.argmax(powers))
    return {
        "test": name,
        "orders": list(orders),
        "statistic": float(powers[best_i]),
        "dominant_order": int(orders[best_i]),
        "phase_rad": float(math.atan2(s[best_i], c[best_i])),
        "powers_by_order": {str(m): float(p) for m, p in zip(orders, powers)},
    }


def interval(hits, n, error):
    lo = 0.0 if hits == 0 else stats.beta.ppf(error / 2, hits, n - hits + 1)
    hi = 1.0 if hits == n else stats.beta.isf(error / 2, hits + 1, n - hits)
    return [float(lo), float(hi)]


def simulated(null, scores, draws, rng, shuffle=False):
    """Stream batches of full multinomial vectors or randomly relabel a histogram."""
    out = np.empty((draws, len(scores)))
    for start in range(0, draws, 4096):
        part = out[start:start + 4096]
        if shuffle:
            x = rng.permuted(np.broadcast_to(null, (len(part), len(null))), axis=1)
        else:
            n, probs = null
            x = rng.multinomial(n, probs, size=len(part))
        for col, fn in enumerate(scores):
            part[:, col] = fn(x)
    return out


def power(reference, alt, cutoff, alpha=.05):
    tail = len(reference) - np.searchsorted(np.sort(reference), alt, side="left")
    hits = int(np.count_nonzero((tail + 1) / (len(reference) + 1) <= cutoff))
    return {"estimate": hits / len(alt), "ci_given_null_bank": interval(hits, len(alt), alpha)}


def stepdown_maxT(obs, bank, pilot, exact=False):
    """Free step-down over a common null. Independent pilot fixes comparable scales."""
    center = pilot.mean(axis=0)
    scale = pilot.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.)
    z = np.round((obs - center) / scale, 10)
    zn = np.round((bank - center) / scale, 10)
    order = np.argsort(-z, kind="stable")
    suffix = np.maximum.accumulate(zn[:, order[::-1]], axis=1)[:, ::-1]
    hits = np.empty(len(z), dtype=np.int64)
    running = 0
    for pos, j in enumerate(order):
        running = max(running, int(np.count_nonzero(suffix[:, pos] >= z[j])))
        hits[j] = running
    offset = int(not exact)
    return (hits + offset) / (len(bank) + offset), hits


def stepdown_minP(obs, bank, exact=False):
    """Scale-free Westfall-Young step-down minP using exact integer tail ranks."""
    b, m = bank.shape
    offset = int(not exact)
    obs_ranks = np.empty(m, dtype=np.int64)
    bank_ranks = np.empty((b, m), dtype=np.int64)
    for j in range(m):
        col = bank[:, j]
        sorted_col = np.sort(col)
        obs_ranks[j] = (b - np.searchsorted(sorted_col, obs[j], side="left")) + offset
        bank_ranks[:, j] = (b - np.searchsorted(sorted_col, col, side="left")) + offset
    order = np.argsort(obs_ranks, kind="stable")
    suffix_min = np.minimum.accumulate(bank_ranks[:, order[::-1]], axis=1)[:, ::-1]
    hits = np.empty(m, dtype=np.int64)
    running = 0
    for pos, j in enumerate(order):
        running = max(running, int(np.count_nonzero(suffix_min[:, pos] <= obs_ranks[j])))
        hits[j] = running
    return (hits + offset) / (b + offset), hits


def attach_resampling(rows, obs, bank, pilot, m, exact=False, group="order", adjust="maxt"):
    """Rows share the same Monte Carlo trials and the same null assumption."""
    obs = np.asarray(obs)
    b = len(bank)
    offset = int(not exact)
    raw = np.count_nonzero(bank >= obs, axis=0)
    if len(rows) > 1:
        adj_maxt, hits_maxt = stepdown_maxT(obs, bank, pilot, exact)
        adj_minp, hits_minp = stepdown_minP(obs, bank, exact)
    else:
        adj_maxt = adj_minp = (raw + offset) / (b + offset)
        hits_maxt = hits_minp = raw
    for j, row in enumerate(rows):
        row.update(p=float((raw[j] + offset) / (b + offset)), resampling_block=group,
                   p_maxT=float(adj_maxt[j]), p_minP=float(adj_minp[j]))
        if exact:
            row["orderings"] = b
        else:
            row.update(extreme_draws=int(raw[j]), mc_tail_ci=interval(int(raw[j]), b, .01 / (2 * m)),
                       mc_maxT_ci=interval(int(hits_maxt[j]), b, .01 / (2 * m)),
                       mc_minP_ci=interval(int(hits_minp[j]), b, .01 / (2 * m)))


def frequency_tests(counts, labels, eligible, args, stream, m):
    n, k, b = sum(counts), len(counts), args.draws
    rows, fn, obs, analytic = [], [], [], []
    point = alternative(k, 1, args.point_p)
    sector = alternative(k, args.width, args.sector_p)
    sector_side = getattr(args, "sector_side", "excess")
    adj_method = getattr(args, "adjust", "maxt")
    if "freq" in eligible:
        x2 = (k * sum(c * c for c in counts) - n * n) / n
        value = float(divergence(counts, args.lam))
        row = {"test": "freq", "x2": x2, "df": k - 1, "cohen_w": math.sqrt(x2 / n),
               "pearson_noncentrality": {"point": noncentrality(n, k, 1, args.point_p),
                                         "sector": noncentrality(n, k, args.width, args.sector_p)},
               "lambda": args.lam, "statistic": value}
        if n <= 2:
            row.update(method="exact multinomial", p=1 / k if max(counts) == 2 else 1.,
                       power={name: {"estimate": sum(x * x for x in prob) if n == 2 and 1 / k <= args.alpha / m else 0.}
                              for name, prob in (("point", point), ("sector", sector))})
            analytic.append(row)
        elif args.calibration == "auto" and n >= 10 * k:
            row.update(method="asymptotic chi-square", p=float(stats.chi2.sf(value, k - 1)), power={})
            for j, (name, prob) in enumerate((("point", point), ("sector", sector))):
                sim = simulated((n, prob), [lambda x: divergence(x, args.lam)], b, stream(30 + j))
                hits = int(np.count_nonzero(sim >= stats.chi2.isf(args.alpha / m, k - 1)))
                row["power"][name] = {"estimate": hits / b, "ci_given_null_bank": interval(hits, b, args.alpha)}
            analytic.append(row)
        else:
            row.update(method="multinomial Monte Carlo")
            rows.append(row)
            fn.append(lambda x: divergence(x, args.lam))
            obs.append(value)
    if "sector" in eligible:
        row = sector_scan(counts, labels, side=sector_side)
        scan_fn = (lambda x: scan_scores(x, side=sector_side))
        if args.sector_null == "labels":
            row.update(method="conditional permutation of pocket frequencies on rim",
                       scope="spatial clustering conditional on the observed histogram")
            bank = simulated(counts, [scan_fn], b, stream(4), True)
            attach_resampling([row], [row["llr"]], bank, None, m, group="rim_labels", adjust=adj_method)
            analytic.append(row)
        else:
            row.update(method=f"uniform multinomial {'two-sided ' if sector_side == 'both' else ''}maximum scan")
            rows.append(row)
            fn.append(scan_fn)
            obs.append(row["llr"])
    if "arc" in eligible:
        row = arc_test(counts, labels, args, side=sector_side)
        mask = _arc_mask(labels, args.arc_start, args.width)
        row.update(method=f"uniform multinomial {"two-sided " if sector_side == "both" else ""}fixed arc")
        rows.append(row)
        fn.append(lambda x, _m=mask: arc_scores(x, _m, side=sector_side))
        obs.append(row["llr"])
    if "max_pocket" in eligible:

        row = max_pocket_test(counts, labels)
        row.update(method="uniform multinomial maximum pocket LLR")
        rows.append(row)
        fn.append(max_pocket_scores)
        obs.append(row["llr"])
    if "harmonic1" in eligible:
        row = harmonic_test(counts, labels, orders=(1,), name="harmonic1")
        row.update(method="uniform multinomial circular Rayleigh harmonic (m=1)")
        rows.append(row)
        fn.append(harmonic1_scores)
        obs.append(row["statistic"])
    if "harmonics" in eligible:
        row = harmonic_test(counts, labels, orders=HARMONIC_ORDERS, name="harmonics")
        row.update(method="uniform multinomial circular Fourier max harmonic (m=1..4)")
        rows.append(row)
        fn.append(harmonics_scores)
        obs.append(row["statistic"])
    if rows:
        null = (n, [1 / k] * k)
        bank = simulated(null, fn, b, stream(0))
        pilot = simulated(null, fn, 511, stream(5)) if len(rows) > 1 else None
        attach_resampling(rows, obs, bank, pilot, m, group="iid_uniform", adjust=adj_method)
        for row in rows:
            row["power"] = {}
        for j, (name, probs) in enumerate((("point", point), ("sector", sector))):
            model = simulated((n, probs), fn, b, stream(1 + j * 5))
            for col, row in enumerate(rows):
                row["power"][name] = power(bank[:, col], model[:, col], args.alpha / m, args.alpha)
    for row in analytic + rows:
        if row["test"] == "freq":
            row["power_first_step"] = row["power"]["point"]["estimate"]
    return analytic + rows


def _rect_multinomial_prob(n, k, p1, lo, hi):
    """Exact P(lo <= X_i <= hi for all i) for p=(p1, q, ..., q) via Levin's Poisson identity."""
    if n == 0:
        return 1.0 if lo <= 0 <= hi else 0.0
    if k == 1:
        return 1.0 if lo <= n <= hi else 0.0
    if lo > hi or n < k * lo or n > k * hi:
        return 0.0
    if lo <= 0 and hi >= n:
        return 1.0
    r_idx = n - k * lo
    m = r_idx + 1
    grid = np.arange(lo, hi + 1, dtype=np.int64)
    lam1 = n * p1
    lam2 = n * (1.0 - p1) / (k - 1)
    la = stats.poisson.logpmf(grid, lam1)
    lb = stats.poisson.logpmf(grid, lam2)
    log_sa = float(special.logsumexp(la))
    log_sb = float(special.logsumexp(lb))
    if not (math.isfinite(log_sa) and math.isfinite(log_sb)):
        return 0.0
    a = np.exp(la - log_sa)[:m]
    b = np.exp(lb - log_sb)[:m]

    def conv_trunc(u, v):
        if len(u) == 1:
            return (u[0] * v)[:m]
        if len(v) == 1:
            return (v[0] * u)[:m]
        out_len = min(m, len(u) + len(v) - 1)
        size = 1 << (len(u) + len(v) - 2).bit_length()
        res = np.fft.irfft(np.fft.rfft(u, size) * np.fft.rfft(v, size), size)[:out_len]
        return np.maximum(0.0, res)

    pow_vec = np.array([1.0], dtype=np.float64)
    base = b
    exp = k - 1
    while exp > 0:
        if exp & 1:
            pow_vec = conv_trunc(pow_vec, base)
        exp >>= 1
        if exp:
            base = conv_trunc(base, base)
    joint = conv_trunc(a, pow_vec)
    if r_idx >= len(joint) or joint[r_idx] <= 0.0:
        return 0.0
    log_pn = n * math.log(n) - n - math.lgamma(n + 1)
    log_prob = log_sa + (k - 1) * log_sb + math.log(float(joint[r_idx])) - log_pn
    return float(min(1.0, math.exp(log_prob)))


def _box_for_tau(n, p_lo, p_hi, tau):
    """Exact nested IUT rectangle [l, u] for marginal tail threshold tau."""
    if tau >= 1.0:
        return 0, n
    lo = int(stats.binom.ppf(max(0.0, 1.0 - tau), n, p_lo)) + 1
    while lo > 0 and stats.binom.sf(lo - 2, n, p_lo) <= tau:
        lo -= 1
    while lo <= n and stats.binom.sf(lo - 1, n, p_lo) > tau:
        lo += 1
    hi = int(stats.binom.ppf(min(1.0, tau), n, p_hi))
    while hi < n and stats.binom.cdf(hi + 1, n, p_hi) <= tau:
        hi += 1
    while hi >= 0 and stats.binom.cdf(hi, n, p_hi) > tau:
        hi -= 1
    return lo, hi


def _frey_boundary_size(n, k, margin_pp, lo, hi):
    """Exact sup_{p in H0} P_p(forall i: lo <= X_i <= hi) via Schur-concavity (Frey 2012)."""
    margin = margin_pp / 100.0
    p_lo, p_hi = 1.0 / k - margin, 1.0 / k + margin
    size_hi = _rect_multinomial_prob(n, k, p_hi, lo, hi)
    size_lo = _rect_multinomial_prob(n, k, p_lo, lo, hi)
    side = "upper" if size_hi >= size_lo else "lower"
    return max(size_hi, size_lo), side, size_lo, size_hi


def frey_acceptance(n, k, margin_pp, alpha):
    """Largest nested IUT rectangle [lo, hi] whose exact multinomial H0 size is <= alpha."""
    margin = margin_pp / 100.0
    p_lo, p_hi = 1.0 / k - margin, 1.0 / k + margin
    c_lo, c_hi = n // k, (n + k - 1) // k
    tau_min = max(float(stats.binom.sf(c_lo - 1, n, p_lo)),
                  float(stats.binom.cdf(c_hi, n, p_hi)))
    l_min, u_min = _box_for_tau(n, p_lo, p_hi, tau_min)
    size_min, _, _, _ = _frey_boundary_size(n, k, margin_pp, l_min, u_min)
    if size_min > alpha:
        return n + 1, -1, 0.0
    lo_tau = max(alpha, tau_min)
    l0, u0 = _box_for_tau(n, p_lo, p_hi, lo_tau)
    if _frey_boundary_size(n, k, margin_pp, l0, u0)[0] > alpha:
        lo_tau = tau_min
    hi_tau = 1.0
    for _ in range(32):
        mid = 0.5 * (lo_tau + hi_tau)
        lm, um = _box_for_tau(n, p_lo, p_hi, mid)
        if _frey_boundary_size(n, k, margin_pp, lm, um)[0] <= alpha:
            lo_tau = mid
        else:
            hi_tau = mid
    l_best, u_best = _box_for_tau(n, p_lo, p_hi, lo_tau)
    best_size = _frey_boundary_size(n, k, margin_pp, l_best, u_best)[0]
    while True:
        t_l = float(stats.binom.sf(l_best - 2, n, p_lo)) if l_best > 0 else 2.0
        t_u = float(stats.binom.cdf(u_best + 1, n, p_hi)) if u_best < n else 2.0
        t_next = min(t_l, t_u)
        if t_next > 1.0:
            break
        ln = l_best - 1 if t_l <= t_next + 1e-15 else l_best
        un = u_best + 1 if t_u <= t_next + 1e-15 else u_best
        sz = _frey_boundary_size(n, k, margin_pp, ln, un)[0]
        if sz <= alpha:
            l_best, u_best, best_size = ln, un, sz
        else:
            break
    return l_best, u_best, best_size


def equivalence(counts, margin_pp, alpha, method="marginal"):
    """Exact marginal binomial IUT or Frey (2012) exact joint rectangular multinomial equivalence."""
    n, k = sum(counts), len(counts)
    d_m = margin_pp / 100.0
    lo, hi = 1 / k - d_m, 1 / k + d_m
    least, most = min(counts), max(counts)
    left = float(stats.binom.sf(least - 1, n, lo))
    right = float(stats.binom.cdf(most, n, hi))
    p_marg = max(left, right)
    l_obs, u_obs = _box_for_tau(n, lo, hi, p_marg)
    p_frey, worst_side, p_frey_lo, p_frey_hi = _frey_boundary_size(n, k, margin_pp, l_obs, u_obs)
    p_val = p_frey if method == "frey" else p_marg
    lower = interval(least, n, 2 * alpha)[0]
    upper = interval(most, n, 2 * alpha)[1]
    return {
        "test": "tost",
        "tost_method": method,
        "method": ("Frey (2012) exact rectangular multinomial equivalence"
                   if method == "frey" else "all-pocket exact binomial intersection-union"),
        "p": p_val,
        "p_lower": left,
        "p_upper": right,
        "p_marginal_tost": p_marg,
        "p_frey_exact": p_frey,
        "bounds": [lo, hi],
        "margin_pp": margin_pp,
        "observed_min_max": [least, most],
        "nested_box": [l_obs, u_obs],
        "frey_worst_case_boundary": worst_side,
        "frey_boundary_probs": {"lower": p_frey_lo, "upper": p_frey_hi},
        "max_abs_deviation_pp": 100.0 * max(abs(c / n - 1.0 / k) for c in counts),
        "descriptive_margin_pp_at_first_cutoff": 100 * max(1 / k - lower, upper - 1 / k),
    }


def acceptance(n, k, margin_pp, alpha):
    low, high = 1 / k - margin_pp / 100, 1 / k + margin_pp / 100
    left = np.asarray(stats.binom.isf(alpha, n, low), dtype=np.int64) + 1
    right = np.asarray(stats.binom.ppf(alpha, n, high), dtype=np.int64) - 1
    left -= (stats.binom.sf(left - 2, n, low) <= alpha).astype(np.int64)
    right += (stats.binom.cdf(right + 1, n, high) <= alpha).astype(np.int64)
    return left, right


def winner(values, labels, alpha):
    """Select on the first half only. Future half is independent under iid."""
    split = len(values) // 2
    train, hold = values[:split], values[split:]
    selected = max(labels, key=train.count)
    x = hold.count(selected)
    full = max(labels, key=values.count)
    return {"selected_on_prefix": selected, "selection_n": split, "validation_n": len(hold),
            "validation_hits": x, "validation_share": x / len(hold),
            "conditional_holdout_ci": interval(x, len(hold), alpha),
            "full_sample_winner": full,
            "simultaneous_full_ci": interval(values.count(full), len(values), alpha / len(labels)),
            "confidence": 1 - alpha, "ties": "first in numeric label order; 00 last"}


def hierarchy(counts, labels, args):
    """Two-level Dirichlet tree for a fixed arc and its complement."""
    k, n = len(labels), sum(counts)
    inside = arc(rim(k), args.arc_start, args.width)
    grouped = {}
    posterior = {}
    for branch, members in (("arc", inside), ("remainder", [x for x in labels if x not in inside])):
        total = sum(counts[labels.index(x)] for x in members)
        u = args.arc_strength * len(members) / k + total
        v = args.arc_strength * (1 - len(members) / k) + n - total
        mean = u / (u + v)
        grouped[branch] = {"hits": total, "posterior_mass": mean,
                           "credible": [float(t) for t in stats.beta.interval(1 - args.alpha, u, v)]}
        for x in members:
            posterior[x] = mean * (counts[labels.index(x)] + args.within_strength / len(members)) / (total + args.within_strength)
    return {"fixed_arc": list(inside), "prior_mass_strength": args.arc_strength,
            "prior_within_branch_strength": args.within_strength, "branches": grouped,
            "posterior_mean": posterior}


def arl(threshold, up, down, p):
    """Exact mean run length from state zero of the integer CUSUM."""
    index = np.arange(threshold)
    high = index + up
    ok = high < threshold
    low = np.maximum(index - down, 0)
    q = sparse.csr_matrix((np.r_[np.full(ok.sum(), p), np.full(threshold, 1 - p)],
                           (np.r_[index[ok], index], np.r_[high[ok], low])),
                          shape=(threshold, threshold))
    t = spsolve(sparse.eye(threshold, format="csr") - q, np.ones(threshold))
    if not math.isfinite(t[0]) or t[0] <= 0:
        raise ValueError("Numerically unstable ARL. Use a smaller target")
    return float(t[0])


def calibrate_cusum(p0, p1, target):
    """Find the smallest integer boundary with the requested in-control ARL."""
    from fractions import Fraction
    if not (0 < p0 < p1 < 1):
        raise ValueError("CUSUM needs an interior, distinct alternative")
    pos = math.log(p1 / p0)
    ratio = -math.log((1 - p1) / (1 - p0)) / pos
    for limit in (48, 96, 192, 384):
        approx = Fraction(ratio).limit_denominator(limit)
        up, down = approx.denominator, approx.numerator
        if p0 * up < (1 - p0) * down and p1 * up > (1 - p1) * down:
            break
    else:
        raise ValueError("Change too small for the CUSUM grid")
    low, high = 0, 1
    while arl(high, up, down, p0) < target:
        low, high = high, high * 2
        if high > 16384:
            raise ValueError("CUSUM boundary exceeds grid. Choose a larger shift or smaller ARL")
    while high - low > 1:
        mid = (low + high) // 2
        if arl(mid, up, down, p0) >= target:
            high = mid
        else:
            low = mid
    return {"up": up, "down": down, "threshold": high, "target_arl0": target,
            "arl0": arl(high, up, down, p0), "arl1": arl(high, up, down, p1)}


def alarm_probability(config, p, n):
    """Probability of absorption by the horizon. Skip expensive large grids."""
    h = config["threshold"]
    if h * n > 25_000_000 or n > 100000:
        return None
    pos = np.arange(h)
    high = pos + config["up"]
    low = np.maximum(0, pos - config["down"])
    mass = np.zeros(h + 1)
    mass[0] = 1.
    for _ in range(n):
        mass = (p * np.bincount(np.minimum(high, h), weights=mass[:h], minlength=h + 1)
                + (1 - p) * np.bincount(low, weights=mass[:h], minlength=h + 1))
    return max(0., min(1., 1 - float(mass[:h].sum())))


def cusum(values, k, args, cache):
    """Monitor the likelihood ratio for a fixed categorical alternative."""
    inside = arc(rim(k), args.arc_start, args.width)
    p0 = args.width / k
    p1 = args.width * (args.cusum_p if args.cusum_p is not None else args.sector_p)
    increase = p1 > p0
    key = (p0, p1, args.arl)
    if key not in cache:
        cache[key] = calibrate_cusum(p0 if increase else 1 - p0, p1 if increase else 1 - p1, args.arl)
    config = cache[key]
    first = None
    score = peak = 0
    for j, x in enumerate(values, 1):
        step = config["up"] if (x in inside) == increase else -config["down"]
        score = max(0, score + step)
        peak = max(peak, score)
        if first is None and score >= config["threshold"]:
            first = j
    return {**config, "fixed_arc": list(inside), "arc_p0": p0, "arc_p1": p1,
            "direction": "increase" if increase else "decrease",
            "null_alarm_probability_by_n": alarm_probability(config, p0 if increase else 1 - p0, len(values)),
            "first_alarm_spin_in_segment": first, "peak_grid": peak, "end_grid": score,
            "scope": "one monitor per segment, mean time to first alarm under iid; separate from p-value family"}


# --- Priority 3: Anytime-valid e-process, Shiryaev-Roberts e-detector, exact changepoint & BOCPD ---

def _rim_arc_masks(k):
    """Boolean membership matrix (4*k, k) for all rim arcs of widths 3, 5, 7, 9."""
    masks = []
    widths = []
    for w in WIDTHS:
        for s in range(k):
            row = np.zeros(k, dtype=np.int8)
            for off in range(w):
                row[(s + off) % k] = 1
            masks.append(row)
            widths.append(w)
    return np.asarray(masks, dtype=np.int8), np.asarray(widths, dtype=np.float64)


def _sequential_log_increments(rim_idx, k, family, e_priors):
    """Exact sequential log-likelihood-ratio increments for a test martingale under iid uniform null."""
    n = len(rim_idx)
    priors = np.asarray(e_priors, dtype=np.float64)
    m_p = len(priors)
    log_k = math.log(k)

    counts = np.zeros(k, dtype=np.float64)
    log_w_dm = np.zeros(m_p, dtype=np.float64) - math.log(m_p)
    dm_log_e = np.empty(n, dtype=np.float64)
    for t, x in enumerate(rim_idx):
        pred = (counts[x] + priors) / (t + k * priors)
        log_inc = np.log(pred) + log_k
        log_w_dm = log_w_dm + log_inc
        dm_log_e[t] = float(special.logsumexp(log_w_dm))
        counts[x] += 1.0

    if family == "multinomial":
        return dm_log_e

    masks, widths = _rim_arc_masks(k)
    n_arcs = len(widths)
    p0_arc = widths / k
    q0_arc = 1.0 - p0_arc
    hits = np.zeros(n_arcs, dtype=np.float64)
    log_w_arc = np.zeros(n_arcs, dtype=np.float64) - math.log(n_arcs)
    arc_log_e = np.empty(n, dtype=np.float64)
    for t, x in enumerate(rim_idx):
        in_arc = masks[:, x]
        denom = t + 1.0
        p_hat = (hits + 0.5) / denom
        lr = np.where(in_arc == 1, p_hat / p0_arc, (1.0 - p_hat) / q0_arc)
        log_w_arc = log_w_arc + np.log(lr)
        arc_log_e[t] = float(special.logsumexp(log_w_arc))
        hits += in_arc

    return np.logaddexp(dm_log_e - math.log(2.0), arc_log_e - math.log(2.0))


def eprocess(values, k, args):
    """Anytime-valid test martingale against iid uniform null (Ville's inequality: P_0(sup E_t >= 1/alpha) <= alpha)."""
    wheel = rim(k)
    idx_map = {v: i for i, v in enumerate(wheel)}
    rim_idx = np.fromiter((idx_map[v] for v in values), dtype=np.int32, count=len(values))
    family = getattr(args, "e_family", "multinomial")
    priors = getattr(args, "e_priors", [0.5, 1.0, 5.0])
    log_e = _sequential_log_increments(rim_idx, k, family, priors)
    log_thr = -math.log(args.alpha)
    hits = np.flatnonzero(log_e >= log_thr)
    first = int(hits[0] + 1) if len(hits) else None
    max_log = float(log_e.max()) if len(log_e) else 0.0
    final_log = float(log_e[-1]) if len(log_e) else 0.0
    return {
        "method": "anytime-valid test martingale (Dirichlet-Multinomial / circular arc mixture)",
        "family": family,
        "priors": list(priors),
        "alpha": args.alpha,
        "threshold": 1.0 / args.alpha,
        "log_threshold": log_thr,
        "log_e_final": final_log,
        "log_e_max": max_log,
        "e_final": float(math.exp(min(final_log, 700.0))),
        "e_max": float(math.exp(min(max_log, 700.0))),
        "first_alarm_spin_in_segment": first,
        "alarm_triggered": first is not None,
        "scope": "anytime-valid sequential test under iid uniform null (Ville guarantee); separate from fixed-sample p-value family",
    }


def _edetector_log_sr(rim_idx, k, family, e_priors):
    """Shiryaev-Roberts e-detector R_t with exact ARL_0 >= A guarantee."""
    n = len(rim_idx)
    priors = np.asarray(e_priors, dtype=np.float64)
    m_p = len(priors)
    log_k = math.log(k)

    log_r_components = []
    for gamma in (0.97, 0.992, 0.998):
        eff_counts = np.zeros(k, dtype=np.float64)
        eff_n = 0.0
        a0 = float(priors[min(1, m_p - 1)])
        log_r = -math.inf
        trace = np.empty(n, dtype=np.float64)
        for t, x in enumerate(rim_idx):
            q = (eff_counts[x] + a0) / (eff_n + k * a0)
            log_e_t = math.log(q) + log_k
            log_r = np.logaddexp(log_r, 0.0) + log_e_t
            trace[t] = log_r
            eff_counts *= gamma
            eff_counts[x] += 1.0
            eff_n = eff_n * gamma + 1.0
        log_r_components.append(trace)

    dm_sr = special.logsumexp(np.vstack(log_r_components), axis=0) - math.log(len(log_r_components))
    if family == "multinomial":
        return dm_sr

    masks, widths = _rim_arc_masks(k)
    p0_arc = widths / k
    q0_arc = 1.0 - p0_arc
    arc_traces = []
    for mult in (1.5, 2.2):
        p1_arc = np.minimum(0.95, mult * p0_arc)
        q1_arc = 1.0 - p1_arc
        log_hit = np.log(p1_arc / p0_arc)
        log_miss = np.log(q1_arc / q0_arc)
        log_r_vec = np.full(len(widths), -math.inf, dtype=np.float64)
        trace = np.empty(n, dtype=np.float64)
        log_n_arcs = math.log(len(widths))
        for t, x in enumerate(rim_idx):
            in_arc = masks[:, x]
            step = np.where(in_arc == 1, log_hit, log_miss)
            log_r_vec = np.logaddexp(log_r_vec, 0.0) + step
            trace[t] = float(special.logsumexp(log_r_vec)) - log_n_arcs
        arc_traces.append(trace)
    arc_sr = special.logsumexp(np.vstack(arc_traces), axis=0) - math.log(len(arc_traces))
    return np.logaddexp(dm_sr - math.log(2.0), arc_sr - math.log(2.0))


def edetector(values, k, args):
    """Shiryaev-Roberts e-detector for abrupt or late regime shifts with exact ARL_0 >= target."""
    wheel = rim(k)
    idx_map = {v: i for i, v in enumerate(wheel)}
    rim_idx = np.fromiter((idx_map[v] for v in values), dtype=np.int32, count=len(values))
    family = getattr(args, "e_family", "multinomial")
    priors = getattr(args, "e_priors", [0.5, 1.0, 5.0])
    target_arl = float(args.arl)
    log_thr = math.log(target_arl)
    log_sr = _edetector_log_sr(rim_idx, k, family, priors)
    hits = np.flatnonzero(log_sr >= log_thr)
    first = int(hits[0] + 1) if len(hits) else None
    max_log = float(log_sr.max()) if len(log_sr) else -math.inf
    final_log = float(log_sr[-1]) if len(log_sr) else -math.inf
    return {
        "method": "Shiryaev-Roberts e-detector (exact ARL_0 >= target under iid uniform null)",
        "family": family,
        "target_arl0": target_arl,
        "log_threshold": log_thr,
        "log_stat_final": final_log,
        "log_stat_max": max_log,
        "stat_final": float(math.exp(min(final_log, 700.0))) if math.isfinite(final_log) else 0.0,
        "stat_max": float(math.exp(min(max_log, 700.0))) if math.isfinite(max_log) else 0.0,
        "first_alarm_spin_in_segment": first,
        "alarm_triggered": first is not None,
        "scope": "sequential changepoint monitor with ARL_0 >= target; separate from fixed-sample p-value family",
    }


def changepoint(values, k, args):
    """Exact O(n) single-split Dirichlet-Multinomial Bayes factor + Adams-MacKay BOCPD."""
    wheel = rim(k)
    idx_map = {v: i for i, v in enumerate(wheel)}
    x = np.fromiter((idx_map[v] for v in values), dtype=np.int32, count=len(values))
    n = len(x)
    alpha0 = float(getattr(args, "cp_prior", 2.5))
    hazard = float(getattr(args, "hazard", 0.002))
    a_sum = k * alpha0

    def dm_prefix_logml(seq):
        counts = np.zeros(k, dtype=np.float64)
        out = np.zeros(len(seq) + 1, dtype=np.float64)
        acc = 0.0
        for t, v in enumerate(seq):
            acc += math.log(counts[v] + alpha0) - math.log(t + a_sum)
            counts[v] += 1.0
            out[t + 1] = acc
        return out

    pref_ll = dm_prefix_logml(x)
    suff_ll = dm_prefix_logml(x[::-1])[::-1]
    log_ml_null = float(pref_ll[n])

    if n < 2:
        return {
            "method": "exact Dirichlet-Multinomial single-split Bayes factor + BOCPD",
            "cp_prior": alpha0, "hazard": hazard, "single_split_log_bf10": 0.0,
            "exploratory_map_split_after": None, "posterior_split_ci_90": None,
            "bocpd_max_cp_prob": 0.0, "bocpd_map_run_length_final": n,
        }

    split_ll = pref_ll[1:n] + suff_ll[1:n]
    log_ml_alt = float(special.logsumexp(split_ll) - math.log(n - 1))
    log_bf10 = log_ml_alt - log_ml_null
    post = np.exp(split_ll - special.logsumexp(split_ll))
    map_split = int(np.argmax(post) + 1)
    cdf = np.cumsum(post)
    ci_lo = int(np.searchsorted(cdf, 0.05) + 1)
    ci_hi = int(np.searchsorted(cdf, 0.95) + 1)

    log_h = math.log(hazard)
    log_1mh = math.log(1.0 - hazard)
    max_states = min(n + 1, 600)
    run_lens = np.array([0], dtype=np.int32)
    counts_mat = np.zeros((1, k), dtype=np.float64)
    log_r = np.array([0.0], dtype=np.float64)
    cp_probs = np.zeros(n, dtype=np.float64)
    for t, v in enumerate(x):
        pred_log = np.log((counts_mat[:, v] + alpha0) / (run_lens + a_sum))
        log_growth = log_r + pred_log + log_1mh
        log_cp = float(special.logsumexp(log_r + pred_log)) + log_h
        new_log_r = np.empty(len(log_r) + 1, dtype=np.float64)
        new_log_r[0] = log_cp
        new_log_r[1:] = log_growth
        new_log_r -= float(special.logsumexp(new_log_r))
        cp_probs[t] = float(math.exp(new_log_r[0]))
        new_counts = np.empty((len(run_lens) + 1, k), dtype=np.float64)
        new_counts[0] = 0.0
        new_counts[1:] = counts_mat
        new_counts[1:, v] += 1.0
        new_lens = np.empty(len(run_lens) + 1, dtype=np.int32)
        new_lens[0] = 0
        new_lens[1:] = run_lens + 1
        if len(new_log_r) > max_states:
            keep = np.argpartition(new_log_r[1:], -(max_states - 1))[-(max_states - 1):] + 1
            keep = np.concatenate(([0], np.sort(keep)))
            new_log_r = new_log_r[keep]
            new_log_r -= float(special.logsumexp(new_log_r))
            new_counts = new_counts[keep]
            new_lens = new_lens[keep]
        log_r, counts_mat, run_lens = new_log_r, new_counts, new_lens

    map_rl_final = int(run_lens[int(np.argmax(log_r))])
    top_idx = np.argsort(-cp_probs)[:5]
    return {
        "method": "exact Dirichlet-Multinomial single-split Bayes factor + Adams-MacKay BOCPD",
        "cp_prior": alpha0,
        "hazard": hazard,
        "log_marginal_likelihood_stationary": log_ml_null,
        "log_marginal_likelihood_single_split": log_ml_alt,
        "single_split_log_bf10": float(log_bf10),
        "exploratory_map_split_after": map_split,
        "posterior_split_ci_90": [ci_lo, ci_hi],
        "bocpd_max_cp_prob": float(cp_probs.max()),
        "bocpd_map_run_length_final": map_rl_final,
        "bocpd_top_changepoints": [{"spin": int(i + 1), "cp_prob": float(cp_probs[i])} for i in top_idx],
    }


# --- Priority 4: Discrete circular models & chronological holdout validation with Newey-West HAC ---

def _circular_design(k, order):
    theta = 2.0 * math.pi * np.arange(k, dtype=np.float64) / k
    cols = []
    for m in range(1, order + 1):
        cols.append(np.cos(m * theta))
        cols.append(np.sin(m * theta))
    return np.column_stack(cols)


def _fit_circular_counts(counts_rim, order, reg):
    """L2-penalized MLE for discrete circular exponential family of harmonic order M."""
    counts = np.asarray(counts_rim, dtype=np.float64)
    n = float(counts.sum())
    k = len(counts)
    X = _circular_design(k, order)
    p_dim = X.shape[1]

    def obj_grad(beta):
        eta = X @ beta
        lse = float(special.logsumexp(eta))
        probs = np.exp(eta - lse)
        nll = -(float(np.dot(counts, eta)) - n * lse) + 0.5 * reg * float(np.dot(beta, beta))
        grad = X.T @ (n * probs - counts) + reg * beta
        return nll, grad

    res = optimize.minimize(obj_grad, np.zeros(p_dim, dtype=np.float64), jac=True, method="L-BFGS-B")
    beta = res.x
    eta = X @ beta
    lse = float(special.logsumexp(eta))
    probs = np.exp(eta - lse)
    ll = float(np.dot(counts, eta) - n * lse)
    return {
        "order": int(order),
        "reg": float(reg),
        "beta": beta,
        "probs": probs,
        "log_likelihood": ll,
        "aic": float(2 * p_dim - 2 * ll),
        "bic": float(p_dim * math.log(max(n, 1.0)) - 2 * ll),
        "converged": bool(res.success),
    }


def _newey_west_mean_ci(diffs, alpha=0.05, bandwidth=None):
    """Paired mean difference with Newey-West HAC standard error and normal CI."""
    d_arr = np.asarray(diffs, dtype=np.float64)
    n = len(d_arr)
    mean = float(d_arr.mean())
    if n < 2:
        return {"mean": mean, "se_hac": 0.0, "bandwidth": 0, "ci": [mean, mean],
                "improves": False, "z": 0.0, "p_two_sided": 1.0}
    if bandwidth is None:
        bandwidth = max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    bandwidth = min(bandwidth, n - 1)
    xc = d_arr - mean
    gamma0 = float(np.dot(xc, xc)) / n
    var = gamma0
    for lag in range(1, bandwidth + 1):
        w = 1.0 - lag / (bandwidth + 1.0)
        cov = float(np.dot(xc[lag:], xc[:-lag])) / n
        var += 2.0 * w * cov
    se = math.sqrt(max(var, 0.0) / n)
    z_crit = float(stats.norm.isf(alpha / 2.0))
    lo, hi = mean - z_crit * se, mean + z_crit * se
    z_stat = mean / se if se > 0 else (math.copysign(math.inf, mean) if mean != 0 else 0.0)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat))) if math.isfinite(z_stat) else 0.0
    return {
        "mean": mean,
        "se_hac": se,
        "bandwidth": int(bandwidth),
        "ci": [lo, hi],
        "z": z_stat if math.isfinite(z_stat) else 0.0,
        "p_two_sided": p_val,
        "improves": bool(lo > 0.0),
    }


def _scoring_losses(probs, rim_seq):
    p_obs = np.clip(probs[rim_seq], 1e-15, 1.0)
    log_loss = -np.log(p_obs)
    sum_p2 = float(np.dot(probs, probs))
    brier = 1.0 - 2.0 * p_obs + sum_p2
    return log_loss, brier


def circular_model(values, labels, args, ordered=True):
    """Discrete circular harmonic models (Mardia-Sriram / discrete von Mises) with leak-free holdout."""
    k = len(labels)
    wheel = rim(k)
    idx_map = {v: i for i, v in enumerate(wheel)}
    rim_seq = np.fromiter((idx_map[v] for v in values), dtype=np.int32, count=len(values))
    n = len(rim_seq)
    max_order = int(getattr(args, "circular_order", 4))
    reg_grid = list(getattr(args, "circular_reg", [0.01, 0.1, 1.0, 10.0]))
    holdout_frac = float(getattr(args, "holdout_frac", 0.2))

    full_counts = np.bincount(rim_seq, minlength=k).astype(np.float64)
    full_ll_unif = -n * math.log(k)
    fits = []
    for order in range(1, max_order + 1):
        fit = _fit_circular_counts(full_counts, order, reg=min(reg_grid))
        fits.append({
            "order": order,
            "reg": fit["reg"],
            "log_likelihood": fit["log_likelihood"],
            "lrt_vs_uniform": float(2.0 * (fit["log_likelihood"] - full_ll_unif)),
            "df": 2 * order,
            "aic": fit["aic"],
            "bic": fit["bic"],
            "converged": fit["converged"],
        })
    best_aic = min(fits, key=lambda r: r["aic"])["order"]
    best_bic = min(fits, key=lambda r: r["bic"])["order"]

    out = {
        "method": "discrete circular exponential family (Mardia-Sriram / discrete von Mises) on standard rim",
        "max_order": max_order,
        "reg_grid": reg_grid,
        "full_sample_log_likelihood_uniform": float(full_ll_unif),
        "full_sample_models": fits,
        "full_sample_best_aic_order": best_aic,
        "full_sample_best_bic_order": best_bic,
    }

    if not ordered or n < 20:
        out["chronological_validation"] = {
            "status": "skipped",
            "reason": "unknown order" if not ordered else "needs at least 20 ordered observations",
        }
        return out

    hold_n = max(4, int(round(n * holdout_frac)))
    train_n = n - hold_n
    if train_n < 10:
        out["chronological_validation"] = {"status": "skipped", "reason": "training prefix too short"}
        return out

    train_seq = rim_seq[:train_n]
    hold_seq = rim_seq[train_n:]

    inner_val_n = max(4, int(round(train_n * 0.25)))
    inner_tr_n = train_n - inner_val_n
    inner_tr_counts = np.bincount(train_seq[:inner_tr_n], minlength=k).astype(np.float64)
    inner_val_seq = train_seq[inner_tr_n:]

    best_cfg = None
    best_val_ll = math.inf
    for order in range(1, max_order + 1):
        for reg in reg_grid:
            f_in = _fit_circular_counts(inner_tr_counts, order, reg)
            ll_v, _ = _scoring_losses(f_in["probs"], inner_val_seq)
            score = float(ll_v.mean())
            if score < best_val_ll:
                best_val_ll = score
                best_cfg = (order, reg)

    sel_order, sel_reg = best_cfg
    train_counts = np.bincount(train_seq, minlength=k).astype(np.float64)
    final_fit = _fit_circular_counts(train_counts, sel_order, sel_reg)

    unif_probs = np.full(k, 1.0 / k, dtype=np.float64)
    emp_probs = (train_counts + 1.0) / (train_n + k)

    ll_mod, br_mod = _scoring_losses(final_fit["probs"], hold_seq)
    ll_uni, br_uni = _scoring_losses(unif_probs, hold_seq)
    ll_emp, br_emp = _scoring_losses(emp_probs, hold_seq)

    out["chronological_validation"] = {
        "status": "completed",
        "train_n": int(train_n),
        "holdout_n": int(hold_n),
        "selected_order": int(sel_order),
        "selected_reg": float(sel_reg),
        "mean_log_loss": {
            "circular_model": float(ll_mod.mean()),
            "uniform": float(ll_uni.mean()),
            "empirical_a1": float(ll_emp.mean()),
        },
        "mean_brier": {
            "circular_model": float(br_mod.mean()),
            "uniform": float(br_uni.mean()),
            "empirical_a1": float(br_emp.mean()),
        },
        "paired_log_loss_vs_uniform": _newey_west_mean_ci(ll_uni - ll_mod, args.alpha),
        "paired_brier_vs_uniform": _newey_west_mean_ci(br_uni - br_mod, args.alpha),
        "paired_log_loss_vs_empirical": _newey_west_mean_ci(ll_emp - ll_mod, args.alpha),
        "paired_brier_vs_empirical": _newey_west_mean_ci(br_emp - br_mod, args.alpha),
    }
    return out


def planning(args, k):
    """Standalone fixed-size designs, with independent calibration per sample size."""
    result = []
    sector_side = getattr(args, "sector_side", "excess")
    scan_fn = (lambda x: scan_scores(x, side=sector_side))
    for n in args.sizes:
        def rng(i):
            return np.random.default_rng([args.seed, n, i])
        row = {"n": n, "scan_power": {}}
        reference = simulated((n, [1 / k] * k), [scan_fn], args.draws, rng(0))[:, 0]
        for width in WIDTHS:
            probs = alternative(k, width, args.sector_p)
            alt = simulated((n, probs), [scan_fn], args.draws, rng(width))[:, 0]
            row["scan_power"][str(width)] = power(reference, alt, args.alpha, args.alpha)
        if args.margin_pp is not None:
            lo, hi = acceptance(n, k, args.margin_pp, args.alpha)
            lo, hi = int(lo), int(hi)
            if lo * k <= n <= hi * k:
                def passed(x):
                    return (x.min(axis=1) >= lo) & (x.max(axis=1) <= hi)
                good = int(simulated((n, [1 / k] * k), [passed], args.draws, rng(10)).sum())
            else:
                good = 0
            miss = stats.binom.cdf(lo - 1, n, 1 / k) + stats.binom.sf(hi, n, 1 / k)
            row["tost"] = {"per_pocket_counts": [lo, hi], "feasible": lo * k <= n <= hi * k,
                           "global_power_uniform": good / args.draws,
                           "ci": interval(good, args.draws, args.alpha),
                           "guaranteed_power_bound": max(0., float(1 - k * miss))}
            row["tost_exact_power"] = (_rect_multinomial_prob(n, k, 1.0 / k, lo, hi)
                                       if lo <= hi else 0.0)
            fl, fu, f_size = frey_acceptance(n, k, args.margin_pp, args.alpha)
            row["frey_exact_power"] = {
                "exact_power": _rect_multinomial_prob(n, k, 1.0 / k, fl, fu) if fl <= fu else 0.0,
                "acceptance_box": [fl, fu] if fl <= fu else None,
                "boundary_size": f_size,
            }
        result.append(row)
    return {"sizes": result, "seed": args.seed, "draws": args.draws, "alpha_per_standalone_test": args.alpha,
            "sector_side": sector_side, "freq_profile": getattr(args, "freq_profile", None),
            "tost_method": getattr(args, "tost_method", "marginal"),
            "scenario": "fixed one elevated arc with uniform remainder, or uniform for TOST",
            "sector_p_per_pocket": args.sector_p, "margin_pp": args.margin_pp}
