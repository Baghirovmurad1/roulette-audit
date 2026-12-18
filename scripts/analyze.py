"""Local roulette audit. QUICK and RECONCILE use only the standard library. See --help."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import io
from itertools import permutations
import json
import math
from pathlib import Path
import platform
import re
import sys

VERSION = "3.1.0"
RED = frozenset("1 3 5 7 9 12 14 16 18 19 21 23 25 27 30 32 34 36".split())
META = ("source_id", "wheel_id", "rng_id", "mechanism", "channel",
        "rules_id", "session_id", "provenance")
FAMILIES = ("freq", "repeat", "shift")
FREQ_PROFILES = {
    "baseline": ("freq", "sector"),
    "compact": ("freq", "sector", "max_pocket", "harmonic1", "harmonics"),
}
ORDER_PROFILES = {
    "basic": ("repeat", "shift"),
    "extended": ("repeat", "shift", "lags", "disp", "dist_shift", "mi"),
}
FREQ_TESTS = ("freq", "sector", "arc", "max_pocket", "harmonic1", "harmonics")
ORDER_TESTS = ("repeat", "shift", "lags", "disp", "dist_shift", "mi")
ALL_TESTS = FREQ_TESTS + ORDER_TESTS + ("tost", "pocket")


def pockets(profile):
    return tuple(str(i) for i in range(37)) + (("00",) if profile == "us" else ())


def theory(profile):
    """Net profit at a unit stake. A half loss applies only to FR even chances."""
    k = len(pockets(profile))
    bets = {"zero_position": (0, 0), "straight": (1, 35), "split": (2, 17),
            "street": (3, 11), "corner": (4, 8), "six_line": (6, 5),
            "dozen_or_column": (12, 2), "even_money": (18, 1)}
    if profile == "us":
        bets["first_five"] = (5, 6)
    result = {}
    for name, (wins, payout) in bets.items():
        net = [Fraction(payout)] * wins + [Fraction(-1)] * (k - wins)
        if not wins:
            net = [Fraction(0)] * k
        if profile == "fr" and wins == 18:
            net[-1] = Fraction(-1, 2)
        mean = sum(net) / k
        var = sum((x - mean) ** 2 for x in net) / k
        result[name] = {"wins": wins, "net_win": payout, "ev": float(mean),
                        "ev_exact": str(mean), "variance": float(var)}
    return {"profile": profile, "k": k, "p_each": 1 / k,
            "even_money_zero": "half loss (La Partage)" if profile == "fr" else "full loss",
            "null": "independent, stationary, uniform pockets within each segment",
            "per_unit": result}


def unique_keys(pairs):
    record = {}
    for key, val in pairs:
        if key in record:
            raise ValueError(f"Duplicate JSON key {key!r}")
        record[key] = val
    return record


def json_value(s):
    def reject(x):
        raise ValueError(f"Invalid JSON number {x}")
    return json.loads(s, object_pairs_hook=unique_keys, parse_constant=reject)


def read_records(data, fmt):
    text = data.decode("utf-8-sig")
    if fmt == "txt":
        if re.search(r"^\s*[,;]|[,;]\s*[,;]|[,;]\s*$", text):
            raise ValueError("Empty delimited outcome in text")
        yield from re.split(r"[,;\s]+", text.strip()) if text.strip() else []
    elif fmt == "csv":
        header = text.split("\n", 1)[0]
        delim = next((x for x in (",", ";", "\t") if x in header), ",")
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim, strict=True)
        fields = [s.strip() for s in next(reader, [])]
        if "outcome" not in fields or len(set(fields)) != len(fields) or "" in fields:
            raise ValueError("CSV needs unique nonempty headers including outcome")
        for row in reader:
            if len(row) != len(fields):
                raise ValueError(f"CSV line {reader.line_num}: wrong field count")
            yield dict(zip(fields, row))
    elif fmt == "json":
        data = json_value(text)
        if not isinstance(data, list):
            raise ValueError("JSON must be an array of outcomes or records")
        yield from data
    elif fmt == "jsonl":
        for line, item in enumerate(text.splitlines(), 1):
            try:
                yield json_value(item)
            except ValueError as exc:
                raise ValueError(f"JSONL line {line}: {exc}") from exc
    else:
        raise ValueError("Use .txt, .csv, .json or .jsonl, or specify --format")


def token(value, name):
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError(f"{name} must be a nonempty string or integer")
    return str(value).strip()


def parse_time(value):
    s = token(value, "timestamp")
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.utcoffset() is None:
        raise ValueError("timestamp needs a UTC offset")
    return dt.astimezone(timezone.utc)


def ingest(records, profile, *, deduplicate=False, unordered=False, defaults=None):
    """Partition in file order, never construct adjacency across a discontinuity."""
    allowed = set(pockets(profile))
    groups, seen, removed, breaks = [], {}, [], []
    last_seq = last_time = None
    prev = None
    total = 0
    for total, raw in enumerate(records, 1):
        r = raw if isinstance(raw, dict) else {"outcome": raw}
        try:
            label = token(r.get("outcome"), "outcome")
            if label not in allowed:
                raise ValueError(f"Invalid {profile} pocket {label!r}")
            if "profile" in r and token(r["profile"], "profile").lower() != profile:
                raise ValueError("Mixed or conflicting profiles. Split the input by profile")
            meta = dict(defaults or {})
            for key in META:
                if key in r:
                    v = token(r[key], key)
                    if key in meta and meta[key] != v:
                        raise ValueError(f"{key} conflicts with command line")
                    meta[key] = v
            if "wheel_id" in meta and "rng_id" in meta:
                raise ValueError("Both wheel_id and rng_id specified")
            mechanism = meta.get("mechanism", "").lower()
            if ((mechanism == "rng" and "wheel_id" in meta) or
                    (mechanism == "mechanical" and "rng_id" in meta)):
                raise ValueError("Device ID conflicts with mechanism")
            seq = stamp = None
            if "sequence" in r:
                value = token(r["sequence"], "sequence")
                if not re.fullmatch("[0-9]+", value):
                    raise ValueError("sequence must be a nonnegative integer")
                seq = int(value)
            if "timestamp" in r:
                stamp = parse_time(r["timestamp"])
            if "event_id" in r:
                eid = token(r["event_id"], "event_id")
                source = tuple(meta.get(key) for key in ("source_id", "wheel_id", "rng_id"))
                if not any(source):
                    raise ValueError("event_id requires a source_id, wheel_id or rng_id")
                key = source, eid
                if key in seen:
                    first, old = seen[key]
                    if old != r:
                        raise ValueError(f"Conflicting event_id, first seen at record {first}")
                    if not deduplicate:
                        raise ValueError(f"Possible reimport from record {first}. Verify before --deduplicate")
                    removed.append({"record": total, "same_as": first})
                    continue
                seen[key] = total, r

            reason = None
            if prev is not None:
                if meta != prev:
                    reason = "metadata_change"
                elif (seq is None) != (last_seq is None) or (stamp is None) != (last_time is None):
                    reason = "order_metadata_change"
                elif not unordered:
                    if seq is not None:
                        if seq <= last_seq:
                            raise ValueError("Sequence reversed or duplicated")
                        if seq > last_seq + 1:
                            reason = "sequence_gap"
                    if stamp is not None and (stamp < last_time or (stamp == last_time and seq is None)):
                        raise ValueError("Timestamp reversed or tied without a sequence tie-breaker")
            if prev is None or reason:
                if reason:
                    breaks.append({"before_record": total, "reason": reason})
                order = ("unknown" if unordered else "sequence" if seq is not None else
                         "timestamp" if stamp is not None else "as_supplied")
                groups.append({"metadata": meta, "order": order, "first_record": total, "values": []})
            group = groups[-1]
            group["values"].append(label)
            group["last_record"] = total
            if stamp is not None:
                group.setdefault("first_time_utc", stamp.isoformat())
                group["last_time_utc"] = stamp.isoformat()
            prev, last_seq, last_time = meta, seq, stamp
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Record {total}: {exc}") from exc
    if not total:
        raise ValueError("The input contains zero observations")
    return groups, {"records": total, "accepted": total - len(removed),
                    "confirmed_reimports_removed": removed, "breaks": breaks,
                    "source_status": "declared metadata only; authenticity and coverage require verification"}


def holm(ps):
    """Monotone step-down adjusted p-values, in original order."""
    adj = [1.0] * len(ps)
    running = 0.0
    for j, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        running = max(running, (len(ps) - j) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def load_stats():
    global np, scipy, stats, d
    try:
        import numpy as np
        import scipy
        from scipy import stats
        import diagnostics as d
    except ImportError as exc:
        raise ValueError("STANDARD and PLAN require the bundled diagnostics.py, NumPy and SciPy") from exc


def exact_interval(hits, n, error):
    return d.interval(hits, n, error)


def estimate(counts, labels, args):
    """Marginal credible intervals and within-segment simultaneous frequency intervals."""
    n, k = sum(counts), len(labels)
    pool = range(k) if args.full else [labels.index(args.pocket)] if args.pocket else [
        max(range(k), key=lambda i: abs(k * counts[i] - n))]
    rows = {}
    for i in pool:
        x = counts[i]
        by_prior = {}
        for a in args.priors:
            u, v = x + a, n - x + (k - 1) * a
            by_prior[str(a)] = {"mean": u / (u + v),
                                "credible": [float(z) for z in stats.beta.interval(1 - args.alpha, u, v)]}
        rows[labels[i]] = {"count": x, "share": x / n, "delta_pp": 100 * (x / n - 1 / k),
                           "simultaneous_ci": exact_interval(x, n, args.alpha / k),
                           "posterior_by_pseudocount": by_prior}
    return {"display": "all" if args.full else "specified" if args.pocket else "largest absolute gap (exploratory)",
            "assumption": "iid within segment; Bonferroni exact CIs across pockets; marginal Bayesian intervals",
            "prior_total_weights": [a * k for a in args.priors], "pockets": rows}


def pocket_test(hits, n, k, args, cutoff):
    """Single, externally specified, upper-tail alternative."""
    p0 = 1 / k
    critical = int(stats.binom.isf(cutoff, n, p0)) + 1
    return {"test": "pocket", "label": args.pocket, "method": "exact binomial upper tail",
            "p": float(stats.binom.sf(hits - 1, n, p0)), "hits": hits,
            "delta_pp": 100 * (hits / n - p0), "critical_hits_first_step": critical,
            "power_first_step": float(stats.binom.sf(critical - 1, n, args.point_p))}


def _disp_expected(rim_counts, n):
    """Exact expected circular rim-displacement counts under uniform random permutation."""
    k = len(rim_counts)
    c = np.asarray(rim_counts, dtype=np.float64)
    exp = np.empty(k, dtype=np.float64)
    exp[0] = float(np.dot(c, c - 1.0)) / n
    for delta in range(1, k):
        exp[delta] = float(np.dot(c, np.roll(c, -delta))) / n
    return exp


def order_stats(mat, red, cuts, expected_numerator, which, *, k=None, rim_of_idx=None,
                disp_exp=None, counts_arr=None, max_lag=8):
    """Order statistics on a batch of permutations (one row per ordering)."""
    rows, n = mat.shape
    scores = {}
    if "repeat" in which:
        r = np.count_nonzero(mat[:, 1:] == mat[:, :-1], axis=1).astype(np.int64)
        scores["repeat"] = np.abs(n * r - expected_numerator)
    if "shift" in which:
        flags = red[mat]
        totals = flags.sum(axis=1, dtype=np.int64)
        maximum = np.zeros(rows, dtype=np.int64)
        for cut in cuts:
            centered = n * flags[:, :cut].sum(axis=1, dtype=np.int64) - cut * totals
            np.maximum(maximum, np.abs(centered), out=maximum)
        scores["shift"] = maximum
    if "lags" in which:
        eff_rate = expected_numerator / (n * (n - 1)) if n > 1 else 0.0
        best = np.zeros(rows, dtype=np.float64)
        hi_lag = min(max_lag, n - 1)
        for h in range(1, hi_lag + 1):
            m_h = n - h
            matches = np.count_nonzero(mat[:, h:] == mat[:, :-h], axis=1).astype(np.float64)
            z = np.abs(matches - m_h * eff_rate) / math.sqrt(m_h)
            np.maximum(best, z, out=best)
        scores["lags"] = np.round(best, 10)
    if "disp" in which:
        r_mat = rim_of_idx[mat]
        deltas = (r_mat[:, 1:] - r_mat[:, :-1]) % k
        offsets = (np.arange(rows, dtype=np.int64) * k)[:, None]
        flat = (deltas + offsets).ravel()
        d_counts = np.bincount(flat, minlength=rows * k).reshape(rows, k).astype(np.float64)
        pos = disp_exp > 0
        stat = np.sum((d_counts[:, pos] - disp_exp[pos]) ** 2 / disp_exp[pos], axis=1)
        scores["disp"] = np.round(stat, 10)
    if "dist_shift" in which:
        bounds = [0] + list(cuts) + [n]
        pos = counts_arr > 0
        c_pos = counts_arr[pos].astype(np.float64)
        total_stat = np.zeros(rows, dtype=np.float64)
        offsets = (np.arange(rows, dtype=np.int64) * k)[:, None]
        for q in range(4):
            a_q, b_q = bounds[q], bounds[q + 1]
            nq = b_q - a_q
            if nq <= 0:
                continue
            sub = mat[:, a_q:b_q]
            flat = (sub + offsets).ravel()
            q_counts = np.bincount(flat, minlength=rows * k).reshape(rows, k).astype(np.float64)
            exp_q = (nq / n) * c_pos
            total_stat += np.sum((q_counts[:, pos] - exp_q) ** 2 / exp_q, axis=1)
        scores["dist_shift"] = np.round(total_stat, 10)
    if "mi" in which:
        m_pairs = n - 1
        k2 = k * k
        pair_code = mat[:, :-1].astype(np.int64) * k + mat[:, 1:].astype(np.int64)
        offsets = (np.arange(rows, dtype=np.int64) * k2)[:, None]
        joint = np.bincount((pair_code + offsets).ravel(), minlength=rows * k2).reshape(rows, k, k)
        row_m = joint.sum(axis=2)
        col_m = joint.sum(axis=1)
        def xlogx(arr):
            return np.where(arr > 0, arr * np.log(np.maximum(arr, 1)), 0.0)
        mi2 = 2.0 * (xlogx(joint).sum(axis=(1, 2)) - xlogx(row_m).sum(axis=1)
                     - xlogx(col_m).sum(axis=1) + m_pairs * math.log(m_pairs))
        scores["mi"] = np.round(np.maximum(0.0, mi2), 10)
    return scores


def permutation(values, counts, labels, which, args, rng, m, pilot_rng):
    """Shared conditional permutations for order diagnostics."""
    n = len(values)
    k = len(labels)
    index = {v: i for i, v in enumerate(labels)}
    x = np.fromiter((index[v] for v in values), dtype=np.int32, count=n)
    red = np.array([v in RED for v in labels])
    cuts = [n * j // 4 for j in (1, 2, 3)]
    numerator = sum(c * (c - 1) for c in counts)
    wheel = d.rim(k)
    rim_map = {v: i for i, v in enumerate(wheel)}
    rim_of_idx = np.array([rim_map[v] for v in labels], dtype=np.int32)
    rim_counts = [counts[index[v]] for v in wheel]
    disp_exp = _disp_expected(rim_counts, n)
    counts_arr = np.asarray(counts, dtype=np.int64)
    kw = dict(k=k, rim_of_idx=rim_of_idx, disp_exp=disp_exp, counts_arr=counts_arr, max_lag=8)
    active = [name for name in ORDER_TESTS if name in which]
    observed = order_stats(x[None, :], red, cuts, numerator, active, **kw)
    exact = n <= 8
    draws = math.factorial(n) if exact else args.draws
    adj_method = getattr(args, "adjust", "maxt")

    def resample(total_draws, generator):
        bank = np.empty((total_draws, len(observed)))
        batch = total_draws if exact else max(1, min(256, 500_000 // max(n, 1)))
        for start in range(0, total_draws, batch):
            part = bank[start:start + batch]
            if exact:
                mat = np.asarray(list(permutations(x)), dtype=np.int32)
            else:
                mat = generator.permuted(np.broadcast_to(x, (len(part), n)), axis=1)
            scores = order_stats(mat, red, cuts, numerator, active, **kw)
            for j, name in enumerate(observed):
                part[:, j] = scores[name]
        return bank

    bank = resample(draws, rng)
    pilot = bank if exact or len(observed) == 1 else resample(511, pilot_rng)
    out = []
    for name in observed:
        test = {"test": name, "method": "exact conditional permutation" if exact else "conditional permutation"}
        if name == "repeat":
            pairs = int(np.count_nonzero(x[1:] == x[:-1]))
            expected = numerator / n
            test.update(adjacent_matches=pairs, expected_matches=expected,
                        delta_pp=100 * (pairs - expected) / (n - 1))
        elif name == "shift":
            flags = red[x]
            total = int(flags.sum())
            deviations = [abs(n * int(flags[:t].sum()) - t * total) for t in cuts]
            test.update(cuts_after=cuts, max_centered_count=max(deviations) / n)
            if max(deviations):
                t = cuts[deviations.index(max(deviations))]
                test.update(exploratory_cut_after=t,
                            red_after_minus_before_pp=100 * float(flags[t:].mean() - flags[:t].mean()))
            else:
                test.update(exploratory_cut_after=None, red_after_minus_before_pp=0.0)
        elif name == "lags":
            hi_lag = min(8, n - 1)
            eff_rate = numerator / (n * (n - 1))
            lag_matches = {}
            lag_z = {}
            for h in range(1, hi_lag + 1):
                cnt = int(np.count_nonzero(x[h:] == x[:-h]))
                lag_matches[str(h)] = cnt
                lag_z[h] = abs(cnt - (n - h) * eff_rate) / math.sqrt(n - h)
            best_lag = max(lag_z, key=lag_z.get)
            test.update(lags_tested=list(range(1, hi_lag + 1)), statistic=float(observed["lags"][0]),
                        exploratory_lag=int(best_lag), lag_matches=lag_matches)
        elif name == "disp":
            rx = rim_of_idx[x]
            deltas = (rx[1:] - rx[:-1]) % k
            d_cnt = np.bincount(deltas, minlength=k)
            pos = disp_exp > 0
            resid = np.where(pos, (d_cnt - disp_exp) / np.sqrt(np.maximum(disp_exp, 1e-12)), 0.0)
            best_delta = int(np.argmax(np.abs(resid)))
            test.update(statistic=float(observed["disp"][0]),
                        exploratory_displacement=best_delta,
                        observed_at_displacement=int(d_cnt[best_delta]),
                        expected_at_displacement=float(disp_exp[best_delta]))
        elif name == "dist_shift":
            test.update(cuts_after=cuts, statistic=float(observed["dist_shift"][0]))
        elif name == "mi":
            test.update(statistic=float(observed["mi"][0]),
                        mi_nats=float(observed["mi"][0]) / (2.0 * (n - 1)))
        out.append(test)
    obs_vec = [float(v[0]) for v in observed.values()]
    d.attach_resampling(out, obs_vec, bank, pilot, m, exact, group="order", adjust=adj_method)
    return out


def adjust(tests, alpha, method="maxt"):
    """Bonferroni across blocks by planned test count. No assumption across blocks."""
    m = len(tests)
    if m == 0:
        return
    blocks = {}
    for i, r in enumerate(tests):
        name = r.get("resampling_block")
        key = (r.get("segment"), name) if name and method in ("maxt", "minp") else "holm"
        blocks.setdefault(key, []).append(i)
    for key, ids in blocks.items():
        weight = len(ids) / m
        rows = [tests[i] for i in ids]
        if key == "holm":
            point = holm([r["p"] for r in rows])
            lo, hi = [holm([r.get("mc_tail_ci", [r["p"]] * 2)[t] for r in rows]) for t in (0, 1)]
        elif method == "minp":
            point = [r["p_minP"] for r in rows]
            lo, hi = [[r.get("mc_minP_ci", [r["p_minP"]] * 2)[t] for r in rows] for t in (0, 1)]
        else:
            point = [r["p_maxT"] for r in rows]
            lo, hi = [[r.get("mc_maxT_ci", [r["p_maxT"]] * 2)[t] for r in rows] for t in (0, 1)]
        for r, pv, lower, upper in zip(rows, point, lo, hi):
            if key == "holm":
                r.update(p_holm=pv, reject_holm=pv <= alpha * weight)
            if method == "holm":
                r.pop("p_maxT", None)
                r.pop("mc_maxT_ci", None)
                r.pop("p_minP", None)
                r.pop("mc_minP_ci", None)
            adjusted = min(1., pv / weight)
            cutoff = alpha * weight
            r.update(block_weight=weight, p_adjusted=adjusted, reject_adjusted=adjusted <= alpha)
            if lower <= cutoff < upper or (pv <= cutoff) != (upper <= cutoff):
                r["decision"] = "borderline_mc"
            elif adjusted <= alpha:
                r["decision"] = "equivalent" if r["test"] == "tost" else "signal"
            else:
                r["decision"] = "inconclusive"


def plan(n, order, requested):
    eligible, skipped = [], {}
    for name in requested:
        if name in ORDER_TESTS and order == "unknown":
            skipped[name] = "unknown order"
        elif name in ORDER_TESTS:
            min_n = 4 if name in ("shift", "dist_shift") else 3 if name == "lags" else 2
            if n < min_n:
                skipped[name] = "too short"
            else:
                eligible.append(name)
        else:
            eligible.append(name)
    return eligible, skipped


# --- Priority 6: Stdlib-only atomic-token log reconciliation ---

def _banded_levenshtein(a, b, band):
    """Exact banded Levenshtein DP on |j - i| <= band with backtrace rows."""
    m, n = len(a), len(b)
    inf = m + n + 1
    rows = []
    prev_lo = 0
    prev = list(range(min(n, band) + 1))
    rows.append((0, prev))
    for i in range(1, m + 1):
        j_lo = max(0, i - band)
        j_hi = min(n, i + band)
        curr = [inf] * (j_hi - j_lo + 1)
        ai = a[i - 1]
        prev_len = len(prev)
        for idx in range(j_hi - j_lo + 1):
            j = j_lo + idx
            best = inf
            p_same = j - prev_lo
            if 0 <= p_same < prev_len:
                v = prev[p_same] + 1
                if v < best:
                    best = v
            if idx > 0:
                v = curr[idx - 1] + 1
                if v < best:
                    best = v
            if j > 0:
                p_diag = j - 1 - prev_lo
                if 0 <= p_diag < prev_len:
                    v = prev[p_diag] + (0 if ai == b[j - 1] else 1)
                    if v < best:
                        best = v
            curr[idx] = best
        rows.append((j_lo, curr))
        prev_lo, prev = j_lo, curr
    dist = rows[m][1][n - rows[m][0]]
    return dist, rows


def _banded_osa(a, b, band):
    """Exact banded Optimal String Alignment (Damerau-Levenshtein with adjacent swaps)."""
    m, n = len(a), len(b)
    inf = m + n + 1
    prev2_lo, prev2 = 0, []
    prev1_lo, prev1 = 0, list(range(min(n, band) + 1))
    for i in range(1, m + 1):
        j_lo = max(0, i - band)
        j_hi = min(n, i + band)
        curr = [inf] * (j_hi - j_lo + 1)
        ai = a[i - 1]
        ai_prev = a[i - 2] if i >= 2 else None
        p1_len = len(prev1)
        p2_len = len(prev2)
        for idx in range(j_hi - j_lo + 1):
            j = j_lo + idx
            best = inf
            p1_same = j - prev1_lo
            if 0 <= p1_same < p1_len:
                v = prev1[p1_same] + 1
                if v < best:
                    best = v
            if idx > 0:
                v = curr[idx - 1] + 1
                if v < best:
                    best = v
            if j > 0:
                p1_diag = j - 1 - prev1_lo
                if 0 <= p1_diag < p1_len:
                    v = prev1[p1_diag] + (0 if ai == b[j - 1] else 1)
                    if v < best:
                        best = v
            if i >= 2 and j >= 2 and ai == b[j - 2] and ai_prev == b[j - 1]:
                p2_idx = j - 2 - prev2_lo
                if 0 <= p2_idx < p2_len:
                    v = prev2[p2_idx] + 1
                    if v < best:
                        best = v
            curr[idx] = best
        prev2_lo, prev2 = prev1_lo, prev1
        prev1_lo, prev1 = j_lo, curr
    return prev1[n - prev1_lo]


def reconcile_logs(primary_groups, compare_groups, labels, max_diffs=25):
    """Atomic-token reconciliation of two spin logs: Levenshtein, Damerau-OSA, Hamming and histograms."""
    seq_a = [v for g in primary_groups for v in g["values"]]
    seq_b = [v for g in compare_groups for v in g["values"]]
    n_a, n_b = len(seq_a), len(seq_b)
    c_a, c_b = Counter(seq_a), Counter(seq_b)
    hist_diffs = {p: c_b[p] - c_a[p] for p in labels if c_a[p] != c_b[p]}
    l1 = sum(abs(v) for v in hist_diffs.values())
    out = {
        "method": "atomic pocket-token reconciliation (Levenshtein, Damerau-OSA, Hamming, histogram)",
        "primary_n": n_a,
        "compare_n": n_b,
        "length_difference": n_b - n_a,
        "primary_segments": len(primary_groups),
        "compare_segments": len(compare_groups),
        "histogram": {
            "identical": l1 == 0,
            "count_l1_distance": l1,
            "mismatched_pockets": len(hist_diffs),
            "delta_compare_minus_primary": hist_diffs,
        },
    }
    if any(g["order"] == "unknown" for g in primary_groups + compare_groups):
        out["sequence_alignment"] = {"status": "skipped", "reason": "unknown order"}
        return out

    prefix_len = min(n_a, n_b)
    prefix_hamming = sum(x != y for x, y in zip(seq_a, seq_b))
    best_off = None
    if prefix_len > 0:
        max_lag = min(32, max(n_a, n_b) - 1)
        min_ov = max(1, prefix_len // 2)
        for lag in range(-max_lag, max_lag + 1):
            a0 = max(0, -lag)
            b0 = max(0, lag)
            ov = min(n_a - a0, n_b - b0)
            if ov < min_ov:
                continue
            hits = sum(seq_a[a0 + t] == seq_b[b0 + t] for t in range(ov))
            cand = (hits / ov, hits, -abs(lag), lag, ov)
            if best_off is None or cand > best_off:
                best_off = cand

    pref = 0
    while pref < prefix_len and seq_a[pref] == seq_b[pref]:
        pref += 1
    suff = 0
    while suff < (prefix_len - pref) and seq_a[n_a - 1 - suff] == seq_b[n_b - 1 - suff]:
        suff += 1
    a_core = seq_a[pref:n_a - suff]
    b_core = seq_b[pref:n_b - suff]
    m_c, n_c = len(a_core), len(b_core)
    diff_len = abs(m_c - n_c)

    exact_align = True
    lev_dist = 0
    osa_dist = 0
    ops = {"matches": pref + suff, "substitutions": 0, "insertions": 0, "deletions": 0}
    edits = []
    if m_c > 0 or n_c > 0:
        max_band = max(m_c, n_c) if m_c * n_c <= 1_000_000 else max(1024, diff_len)
        band = min(max_band, max(16, diff_len))
        rows = None
        while True:
            lev_dist, rows = _banded_levenshtein(a_core, b_core, band)
            if lev_dist < 2 * (band + 1) - diff_len or band >= max(m_c, n_c):
                break
            if band >= max_band:
                exact_align = False
                break
            band = min(max_band, band * 2)
        osa_dist = _banded_osa(a_core, b_core, band)
        if exact_align and osa_dist >= 2 * (band + 1) - diff_len and band < max(m_c, n_c):
            exact_align = False
        i, j = m_c, n_c
        rev_edits = []
        while i > 0 or j > 0:
            j_lo, row_i = rows[i]
            cur = row_i[j - j_lo]
            if i > 0 and j > 0:
                p_lo, row_p = rows[i - 1]
                if p_lo <= j - 1 < p_lo + len(row_p):
                    diag = row_p[j - 1 - p_lo]
                    if a_core[i - 1] == b_core[j - 1] and cur == diag:
                        ops["matches"] += 1
                        i -= 1
                        j -= 1
                        continue
                    if a_core[i - 1] != b_core[j - 1] and cur == diag + 1:
                        ops["substitutions"] += 1
                        rev_edits.append({"op": "substitute", "primary_pos": i + pref,
                                          "compare_pos": j + pref, "primary": a_core[i - 1],
                                          "compare": b_core[j - 1]})
                        i -= 1
                        j -= 1
                        continue
            if i > 0:
                p_lo, row_p = rows[i - 1]
                if p_lo <= j < p_lo + len(row_p) and cur == row_p[j - p_lo] + 1:
                    ops["deletions"] += 1
                    rev_edits.append({"op": "delete", "primary_pos": i + pref,
                                      "compare_pos": None, "primary": a_core[i - 1], "compare": None})
                    i -= 1
                    continue
            ops["insertions"] += 1
            rev_edits.append({"op": "insert", "primary_pos": None,
                              "compare_pos": j + pref, "primary": None, "compare": b_core[j - 1]})
            j -= 1
        rev_edits.reverse()
        edits = rev_edits[:max_diffs]

    denom = max(n_a, n_b)
    out["sequence_alignment"] = {
        "status": "completed",
        "exact": exact_align,
        "identical": exact_align and lev_dist == 0,
        "levenshtein_distance": int(lev_dist),
        "damerau_osa_distance": int(osa_dist),
        "estimated_adjacent_transpositions": int(max(0, lev_dist - osa_dist)),
        "normalized_edit_rate": (lev_dist / denom) if denom else 0.0,
        "similarity": (1.0 - lev_dist / denom) if denom else 1.0,
        "hamming_distance": prefix_hamming if n_a == n_b else None,
        "prefix_hamming_distance": prefix_hamming,
        "operations": ops,
        "best_constant_offset": ({"compare_minus_primary_lag": best_off[3], "overlap": best_off[4],
                                  "matches": best_off[1], "match_rate": best_off[0]}
                                 if best_off is not None else None),
        "sample_edits_truncated": (ops["substitutions"] + ops["insertions"] + ops["deletions"]) > len(edits),
        "sample_edits": edits,
    }
    return out


def audit(groups, profile, args):
    labels = pockets(profile)
    k = len(labels)
    plans = [plan(len(g["values"]), g["order"], args.tests) for g in groups]
    m = sum(len(pair[0]) for pair in plans)
    standard = args.mode == "standard"
    report = {"segments": []}
    if standard:
        load_stats()
        family_desc = (
            "Holm over all tests" if args.adjust == "holm" else
            "step-down minP per common resampling null and segment; Holm for analytic tests; weighted Bonferroni across blocks"
            if args.adjust == "minp" else
            "step-down maxT per common resampling null and segment; Holm for analytic tests; weighted Bonferroni across blocks"
        )
        report["design"] = {
            "numpy": np.__version__, "scipy": scipy.__version__, "seed": args.seed,
            "draws": args.draws, "alpha": args.alpha, "adjust": args.adjust,
            "family": family_desc,
            "pilot_draws_for_joint_mc": 511, "sector_null": args.sector_null,
            "sector_side": args.sector_side, "freq_profile": args.freq_profile,
            "order_profile": args.order_profile, "tost_method": args.tost_method,
            "lambda": args.lam, "family_size": m, "requested": args.tests,
            "calibration": args.calibration,
            "power_scenario": {"one_pocket_p": args.point_p, "sector_p_per_pocket": args.sector_p,
                               "sector_width": args.width, "others": "uniform remainder",
                               "cutoff": args.alpha / m if m else None,
                               "scope": "conservative marginal alpha / total tests; simulated power conditional on calibration"},
            "min_mc_p": 1 / (args.draws + 1), "mc_tail_family_confidence": 0.99,
            "interval_confidence": 1 - args.alpha, "pocket": args.pocket}
    all_tests, monitor_cache = [], {}
    for idx, (group, (eligible, skipped)) in enumerate(zip(groups, plans)):
        values = group["values"]
        n = len(values)
        by_label = dict.fromkeys(labels, 0)
        for v in values:
            by_label[v] += 1
        counts = list(by_label.values())
        segment = {key: val for key, val in group.items() if key != "values"}
        segment.update(n=n, counts=by_label, expected_per_pocket=n / k, red_count=sum(by_label[v] for v in RED))
        segment["frequency"] = {v: c / n for v, c in by_label.items() if c or args.full}
        notes = []
        if not any(key in group["metadata"] for key in ("wheel_id", "rng_id")):
            notes.append("Device identity unverified")
        if group["order"] == "unknown":
            notes.append("Unknown order; frequency inference assumes independent sampling")
        elif group["order"] == "as_supplied":
            notes.append("Order and continuity assumed from input")
        elif group["order"] == "timestamp":
            notes.append("Timestamp order checked; completeness unverified")
        if n < 5 * k:
            notes.append("Sparse expected counts; exact or Monte Carlo calibration appropriate")
        segment["notes"] = notes
        if standard:
            def stream(component):
                return np.random.default_rng([args.seed, idx, component])

            segment["estimates"] = estimate(counts, labels, args)
            tests = []
            if any(name in eligible for name in FREQ_TESTS):
                tests.extend(d.frequency_tests(counts, labels, eligible, args, stream, m))
            if any(name in eligible for name in ("sector", "harmonic1", "harmonics")):
                notes.append("Standard rim assumed. A scan or harmonic locates an exploratory pattern; physical attribution requires measurements")
            if "pocket" in eligible:
                tests.append(pocket_test(by_label[args.pocket], n, k, args, args.alpha / m))
            if any(name in eligible for name in ORDER_TESTS):
                tests.extend(permutation(values, counts, labels, eligible, args, stream(2), m, stream(3)))
            if "tost" in eligible:
                tests.append(d.equivalence(counts, args.margin_pp, args.alpha / m, method=args.tost_method))
            for row in tests:
                row["segment"] = idx + 1
            if args.winner:
                if n >= 2 and group["order"] != "unknown":
                    segment["winner"] = d.winner(values, labels, args.alpha / len(groups))
                else:
                    skipped["winner"] = "needs at least two ordered observations"
            if args.hierarchy:
                segment["hierarchy"] = d.hierarchy(counts, labels, args)
            if args.cusum:
                if group["order"] == "unknown":
                    skipped["cusum"] = "unknown order"
                else:
                    segment["cusum"] = d.cusum(values, k, args, monitor_cache)
            if args.eprocess:
                if group["order"] == "unknown":
                    skipped["eprocess"] = "unknown order"
                else:
                    segment["eprocess"] = d.eprocess(values, k, args)
            if args.edetector:
                if group["order"] == "unknown":
                    skipped["edetector"] = "unknown order"
                else:
                    segment["edetector"] = d.edetector(values, k, args)
            if args.changepoint:
                if group["order"] == "unknown":
                    skipped["changepoint"] = "unknown order"
                else:
                    segment["changepoint"] = d.changepoint(values, k, args)
            if args.circular_model:
                segment["circular_model"] = d.circular_model(
                    values, labels, args, ordered=(group["order"] != "unknown"))
            if (args.cusum and segment.get("cusum", {}).get("first_alarm_spin_in_segment")) or \
               (args.edetector and segment.get("edetector", {}).get("first_alarm_spin_in_segment")):
                notes.append("Monitor alarm. Review stationarity and records before interpreting pooled estimates")
            segment.update(tests=tests, skipped=skipped)
            all_tests.extend(tests)
        report["segments"].append(segment)
    if standard:
        adjust(all_tests, args.alpha, args.adjust)
        if any("mc_tail_ci" in t for t in all_tests) and 1 / (args.draws + 1) > args.alpha / m:
            report["design"]["warning"] = "MC resolution coarser than conservative alpha / test count threshold"
        for segment in report["segments"]:
            for test in segment["tests"]:
                weak = [key for key, obj in test.get("power", {}).items() if obj["estimate"] < .8]
                if test["test"] == "pocket" and test["power_first_step"] < .8:
                    weak.append("point")
                if weak:
                    segment["notes"].append(f"Low marginal sensitivity for {test['test']}: {', '.join(weak)}")
                if test["test"] in ORDER_TESTS and test["decision"] != "inconclusive":
                    segment["notes"].append("Review exchangeability before interpreting iid frequencies and intervals")
    return report


def parse_lambda(s):
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise argparse.ArgumentTypeError("Use a number or a fraction such as 2/3") from exc


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--profile", choices=("eu", "us", "fr"), required=True,
                   help="EU/US full loss on zero or FR La Partage")
    p.add_argument("--mode", choices=("quick", "standard", "plan", "reconcile"), default="quick")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--file", type=Path, help="Local, UTF-8 encoded history")
    src.add_argument("--spins", help="Quoted text, e.g. '7 00 0 7'")
    p.add_argument("--format", choices=("txt", "csv", "json", "jsonl"))
    cmp_src = p.add_mutually_exclusive_group()
    cmp_src.add_argument("--compare-file", type=Path, help="Second spin history file for atomic-token log reconciliation")
    cmp_src.add_argument("--compare-spins", help="Second inline spin history for atomic-token log reconciliation")
    p.add_argument("--compare-format", choices=("txt", "csv", "json", "jsonl"))
    p.add_argument("--unordered", action="store_true", help="Disable order tests")
    p.add_argument("--deduplicate", action="store_true", help="Confirm identical source/event reimports")
    p.add_argument("--source-id")
    p.add_argument("--mechanism", choices=("mechanical", "rng"))
    p.add_argument("--channel", help="For example live")
    p.add_argument("--provenance", help="Source and collection method")
    p.add_argument("--full", action="store_true", help="Show estimates for every pocket")
    p.add_argument("--tests", help="Comma-separated subset of freq,sector,max_pocket,harmonic1,harmonics,repeat,shift,lags,disp,dist_shift,mi,pocket,tost")
    p.add_argument("--freq-profile", choices=("baseline", "compact"), help="Preset frequency/spatial test family")
    p.add_argument("--order-profile", choices=("basic", "extended"), help="Preset order/dependence test family")
    p.add_argument("--sector-side", choices=("excess", "both"), help="One-sided excess or two-sided sector scan")
    p.add_argument("--pocket", help="Pre-specified pocket for one-sided exact test, implies pocket test")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--draws", type=int, default=9999, help="Fixed Monte Carlo size")
    p.add_argument("--point-p", "--alternative", type=float, default=.04, help="Point alternative")
    p.add_argument("--sector-p", type=float, default=.04, help="Per-pocket probability in an elevated arc")
    p.add_argument("--width", type=int, choices=(3, 5, 7, 9), default=5, help="Model arc width, scan always tests all four")
    p.add_argument("--lambda", dest="lam", type=parse_lambda, default=2 / 3, help="Power divergence (-1,2], default 2/3")
    p.add_argument("--sector-null", choices=("uniform", "labels"), default="uniform")
    p.add_argument("--adjust", choices=("maxt", "minp", "holm"), default="maxt")
    p.add_argument("--winner", action="store_true", help="Honest split and simultaneous full winner intervals")
    p.add_argument("--margin-pp", type=float, help="Predeclared absolute TOST margin in percentage points")
    p.add_argument("--tost-method", choices=("marginal", "frey"), default="marginal",
                   help="Equivalence method: marginal binomial IUT or Frey (2012) exact rectangular multinomial")
    p.add_argument("--arc-start", help="First label of fixed clockwise arc for CUSUM or hierarchy")
    p.add_argument("--hierarchy", action="store_true", help="Dirichlet tree for a predeclared arc")
    p.add_argument("--arc-strength", type=float, default=37.)
    p.add_argument("--within-strength", type=float, default=12.)
    p.add_argument("--cusum", action="store_true", help="Monitor the predeclared arc")
    p.add_argument("--cusum-p", type=float, help="Per-pocket alternative for CUSUM only, defaults to sector-p")
    p.add_argument("--arl", type=float, default=1000., help="Target mean iid null time to first alarm (CUSUM / e-detector)")
    p.add_argument("--eprocess", action="store_true", help="Anytime-valid sequential test martingale")
    p.add_argument("--edetector", action="store_true", help="Shiryaev-Roberts sequential e-detector")
    p.add_argument("--e-family", choices=("multinomial", "combined"), default="multinomial")
    p.add_argument("--e-priors", default="0.5,1,5", help="Dirichlet prior weights for sequential e-process")
    p.add_argument("--changepoint", action="store_true", help="Exact single-split Bayes factor and BOCPD")
    p.add_argument("--cp-prior", type=float, default=2.5, help="Dirichlet concentration for changepoint model")
    p.add_argument("--hazard", type=float, default=0.002, help="Per-spin constant hazard rate for BOCPD")
    p.add_argument("--circular-model", action="store_true", help="Discrete circular harmonic models with chronological holdout")
    p.add_argument("--circular-order", type=int, default=4, help="Maximum harmonic order M in 1..8")
    p.add_argument("--circular-reg", default="0.01,0.1,1,10", help="Comma-separated L2 regularization grid")
    p.add_argument("--holdout-frac", type=float, default=0.2, help="Reserved chronological holdout fraction (0.05..0.5)")
    p.add_argument("--sizes", help="Comma-separated positive sample sizes for plan")
    p.add_argument("--calibration", choices=("mc", "auto"), default="mc",
                   help="auto uses asymptotic chi-square for the selected divergence at 10 expected per pocket")
    p.add_argument("--priors", default="0.5,1,10", help="Symmetric Dirichlet weights per pocket")
    return p


def options(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.format and not args.file:
        p.error("--format requires --file")
    if args.compare_format and not args.compare_file:
        p.error("--compare-format requires --compare-file")
    has_compare = args.compare_file is not None or args.compare_spins is not None
    if has_compare and args.mode not in ("standard", "reconcile"):
        p.error("--compare-file and --compare-spins require --mode standard or reconcile")
    k = len(pockets(args.profile))
    if args.mode != "standard" and (args.tests is not None or args.pocket is not None or
                                    args.order_profile is not None or args.winner or args.cusum or
                                    args.hierarchy or args.eprocess or args.edetector or
                                    args.changepoint or args.circular_model):
        p.error("History diagnostics require --mode standard")
    if args.mode in ("quick", "reconcile") and (args.freq_profile is not None or args.sector_side is not None):
        p.error("--freq-profile and --sector-side require --mode standard or plan")
    if args.sector_side is None:
        args.sector_side = "both" if args.freq_profile == "compact" else "excess"
    if args.mode == "reconcile":
        if (args.file is None and args.spins is None) or not has_compare:
            p.error("Reconcile mode requires both primary (--file/--spins) and compare (--compare-file/--compare-spins)")
        if args.margin_pp is not None:
            p.error("--margin-pp requires --mode standard or plan")
        return args
    if args.mode == "plan":
        if args.file is not None or args.spins is not None or args.sector_null != "uniform":
            p.error("Planning uses a uniform null and simulated data only")
        try:
            args.sizes = list(dict.fromkeys(int(x) for x in (args.sizes or "500,1000").split(",")))
        except ValueError:
            p.error("Use --sizes 500,1000")
        if not all(1 <= x <= 100000000 for x in args.sizes):
            p.error("Planning sizes must be between 1 and 100000000")
    elif args.sizes is not None:
        p.error("--sizes requires --mode plan")
    if args.margin_pp is not None and (args.mode == "quick" or not 0 < args.margin_pp < 100 / k):
        p.error("Use an absolute margin in percentage points strictly between zero and the baseline")
    if args.arc_start is not None or args.hierarchy or args.cusum:
        if args.arc_start not in pockets(args.profile):
            p.error("Specify --arc-start using a valid predefined pocket")
    if args.cusum_p is not None and (not args.cusum or not 0 < args.cusum_p < 1 / args.width
                                     or args.cusum_p == 1 / k):
        p.error("--cusum-p requires CUSUM and a distinct, feasible per-pocket probability")
    if not 10 <= args.arl <= 100000 or not all(.001 <= x <= 1e7 for x in (args.arc_strength, args.within_strength)):
        p.error("Use ARL 10..100000 and prior strengths 0.001..1e7")
    if not -1 < args.lam <= 2:
        p.error("Supported divergence lambda is in (-1,2]")
    if not 1 / k < args.sector_p < 1 / (9 if args.mode == "plan" else args.width):
        p.error("Sector alternative must be elevated and leave positive mass outside the arc")
    if args.mode == "standard" and args.file is None and args.spins is None:
        p.error("STANDARD needs a history")
    if args.pocket is not None and args.pocket not in pockets(args.profile):
        p.error("Invalid --pocket for this profile")
    if args.tests is None:
        if args.freq_profile is not None or args.order_profile is not None:
            chosen = []
            if args.freq_profile is not None:
                chosen.extend(FREQ_PROFILES[args.freq_profile])
            elif args.pocket is None:
                chosen.append("freq")
            if args.order_profile is not None:
                chosen.extend(ORDER_PROFILES[args.order_profile])
            elif args.pocket is None:
                chosen.extend(ORDER_PROFILES["basic"])
            args.tests = list(dict.fromkeys(chosen))
        else:
            args.tests = ["pocket"] if args.pocket is not None else list(FAMILIES)
    else:
        args.tests = list(dict.fromkeys(x.strip() for x in args.tests.split(",") if x.strip()))
        if args.freq_profile is not None:
            args.tests = list(dict.fromkeys(list(FREQ_PROFILES[args.freq_profile]) + args.tests))
        if args.order_profile is not None:
            args.tests = list(dict.fromkeys(args.tests + list(ORDER_PROFILES[args.order_profile])))
    if args.pocket is not None and "pocket" not in args.tests:
        args.tests.append("pocket")
    if args.arc_start is not None and "arc" not in args.tests:
        args.tests.append("arc")
    if "arc" in args.tests and not 2 <= args.width <= k:
        p.error("Arc width must be between 2 and the number of pockets")
    if args.mode == "standard" and args.margin_pp is not None and "tost" not in args.tests:
        args.tests.append("tost")
    if "tost" in args.tests and args.margin_pp is None:
        p.error("Equivalence requires an explicit --margin-pp")
    if args.sector_null == "labels" and "sector" not in args.tests:
        p.error("--sector-null labels requires --tests sector")
    if set(args.tests) - set(ALL_TESTS) or ("pocket" in args.tests and args.pocket is None):
        p.error("Invalid test name in --tests")
    if not (1e-10 <= args.alpha < .5 and 1 / k < args.point_p <= 1):
        p.error("Specify alpha in [1e-10,0.5) and an alternative between the uniform rate and 1")
    if not (99 <= args.draws <= 1_000_000 and args.seed >= 0):
        p.error("Use 99 to 1000000 draws and a nonnegative seed")
    try:
        args.priors = list(dict.fromkeys(float(a) for a in args.priors.split(",")))
    except ValueError:
        p.error("Provide positive comma-separated prior weights")
    if not all(1e-8 <= a <= 1e8 for a in args.priors):
        p.error("Prior weights must be between 1e-8 and 1e8")
    try:
        args.e_priors = list(dict.fromkeys(float(a) for a in args.e_priors.split(",")))
    except ValueError:
        p.error("Provide positive comma-separated --e-priors weights")
    if not args.e_priors or not all(1e-6 <= a <= 1e6 for a in args.e_priors):
        p.error("--e-priors weights must be between 1e-6 and 1e6")
    if not (1e-6 <= args.cp_prior <= 1e6) or not (1e-6 < args.hazard < 0.5):
        p.error("Use --cp-prior in [1e-6, 1e6] and --hazard in (1e-6, 0.5)")
    if not (1 <= args.circular_order <= 8):
        p.error("--circular-order must be between 1 and 8")
    if not (0.05 <= args.holdout_frac <= 0.5):
        p.error("--holdout-frac must be between 0.05 and 0.5")
    try:
        args.circular_reg = list(dict.fromkeys(float(x) for x in args.circular_reg.split(",")))
    except ValueError:
        p.error("Provide positive comma-separated --circular-reg values")
    if not args.circular_reg or not all(1e-8 <= x <= 1e8 for x in args.circular_reg):
        p.error("--circular-reg values must be between 1e-8 and 1e8")
    return args


def _load_source(file_path, spins_text, fmt_opt, args):
    if file_path is not None:
        raw = file_path.read_bytes()
        fmt = fmt_opt or file_path.suffix.lower().lstrip(".")
    else:
        raw = spins_text.encode("utf-8")
        fmt = "txt"
    defaults = {key: token(getattr(args, key), key) for key in META if getattr(args, key, None) is not None}
    groups, quality = ingest(read_records(raw, fmt), args.profile, deduplicate=args.deduplicate,
                             unordered=args.unordered, defaults=defaults)
    quality = dict(quality, sha256=hashlib.sha256(raw).hexdigest(), format=fmt)
    return groups, quality


def run(args):
    report = {"version": VERSION, "python": platform.python_version(), "mode": args.mode,
              "theory": theory(args.profile), "scope": "offline descriptive or diagnostic analysis"}
    if args.mode == "plan":
        load_stats()
        report.update(planning=d.planning(args, len(pockets(args.profile))), numpy=np.__version__, scipy=scipy.__version__)
        return report
    if args.file is None and args.spins is None:
        return report
    groups, quality = _load_source(args.file, args.spins, args.format, args)
    report["quality"] = quality
    compare_report = None
    if args.compare_file is not None or args.compare_spins is not None:
        cmp_groups, cmp_quality = _load_source(args.compare_file, args.compare_spins, args.compare_format, args)
        compare_report = reconcile_logs(groups, cmp_groups, pockets(args.profile))
        compare_report["primary_sha256"] = quality["sha256"]
        compare_report["compare_sha256"] = cmp_quality["sha256"]
        compare_report["compare_quality"] = cmp_quality
    if args.mode == "reconcile":
        report["reconciliation"] = compare_report
        return report
    report.update(audit(groups, args.profile, args))
    if compare_report is not None:
        report["reconciliation"] = compare_report
    return report


def main(argv=None):
    args = options(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":")))
        return 0
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())


