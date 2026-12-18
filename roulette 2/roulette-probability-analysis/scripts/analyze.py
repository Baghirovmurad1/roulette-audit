"""Local roulette audit. QUICK uses only the standard library. See --help."""
import argparse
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

VERSION = "1.0.0"
RED = frozenset("1 3 5 7 9 12 14 16 18 19 21 23 25 27 30 32 34 36".split())
META = ("source_id", "wheel_id", "rng_id", "mechanism", "channel",
        "rules_id", "session_id", "provenance")
FAMILIES = ("freq", "repeat", "shift")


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
    dt = datetime.fromisoformat(token(value, "timestamp"))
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
    global np, scipy, stats
    try:
        import numpy as np
        import scipy
        from scipy import stats
    except ImportError as exc:
        raise ValueError("STANDARD requires NumPy and SciPy in the selected Python environment") from exc


def exact_interval(hits, n, error):
    lo = 0.0 if hits == 0 else stats.beta.ppf(error / 2, hits, n - hits + 1)
    hi = 1.0 if hits == n else stats.beta.isf(error / 2, hits + 1, n - hits)
    return [float(lo), float(hi)]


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
            "power_first_step": float(stats.binom.sf(critical - 1, n, args.alternative))}


def mc_result(hit_count, draws, family_size):
    hits = int(hit_count)
    return {"p": (hits + 1) / (draws + 1), "extreme_draws": hits,
            "mc_tail_ci": exact_interval(hits, draws, .01 / family_size)}


def draw_scores(rng, n, probs, size):
    out = np.empty(size, dtype=np.int64)
    for start in range(0, size, 10000):
        part = out[start:start + 10000]
        vectors = rng.multinomial(n, probs, size=len(part))
        part[:] = np.einsum("ij,ij->i", vectors, vectors)
    return out


def pearson(counts, args, rng, power_rng, m):
    """Use integer sum of squares for ties. Equivalent to Pearson under uniformity."""
    k, n = len(counts), sum(counts)
    score = sum(c * c for c in counts)
    x2 = (k * score - n * n) / n
    result = {"test": "freq", "x2": x2, "df": k - 1, "cohen_w": math.sqrt(x2 / n)}
    cutoff = args.alpha / m
    b = args.draws
    use_asymptotic = args.calibration == "auto" and n >= 10 * k
    # Alternative is one pocket with increased mass, all others equally likely.
    p = args.alternative
    if n <= 2:
        # With two draws the only nontrivial statistic is a collision.
        collision = 1 / k
        detect = n == 2 and collision <= cutoff
        result.update(method="exact multinomial", p=collision if n == 2 and score == 4 else 1.0,
                      power_first_step=p*p + (1-p)**2 / (k-1) if detect else 0.0)
        return result
    alt_score = draw_scores(power_rng, n, [p] + [(1 - p) / (k - 1)] * (k - 1), b)
    if use_asymptotic:
        result.update(method="asymptotic chi-square", p=float(stats.chi2.sf(x2, k - 1)))
        success = (k * alt_score - n * n) / n >= stats.chi2.isf(cutoff, k - 1)
    else:
        reference = np.sort(draw_scores(rng, n, [1 / k] * k, b))
        result.update(method="multinomial Monte Carlo")
        result.update(mc_result(np.count_nonzero(reference >= score), b, m))
        tail = b - np.searchsorted(reference, alt_score, side="left")
        success = (tail + 1) / (b + 1) <= cutoff
    hits = int(np.count_nonzero(success))
    result.update(power_first_step=hits / b,
                  power_ci_given_calibration=exact_interval(hits, b, args.alpha))
    return result


def order_stats(mat, red, cuts, expected_numerator, which):
    """Integer statistics for exact comparison, one row per ordering."""
    n = mat.shape[1]
    scores = {}
    if "repeat" in which:
        r = np.count_nonzero(mat[:, 1:] == mat[:, :-1], axis=1).astype(np.int64)
        scores["repeat"] = np.abs(n * r - expected_numerator)
    if "shift" in which:
        flags = red[mat]
        totals = flags.sum(axis=1, dtype=np.int64)
        maximum = np.zeros(len(mat), dtype=np.int64)
        for cut in cuts:
            centered = n * flags[:, :cut].sum(axis=1, dtype=np.int64) - cut * totals
            np.maximum(maximum, np.abs(centered), out=maximum)
        scores["shift"] = maximum
    return scores


def permutation(values, counts, labels, which, args, rng, m):
    """Shared conditional permutations for two distinct order diagnostics."""
    n = len(values)
    index = {v: i for i, v in enumerate(labels)}
    x = np.fromiter((index[v] for v in values), dtype=np.int32, count=n)
    red = np.array([v in RED for v in labels])
    cuts = [n * j // 4 for j in (1, 2, 3)]
    numerator = sum(c * (c - 1) for c in counts)
    observed = order_stats(x[None, :], red, cuts, numerator, which)
    hits = dict.fromkeys(observed, 0)
    exact = n <= 8
    draws = math.factorial(n) if exact else args.draws
    batch = draws if exact else max(1, min(512, 1_000_000 // n))
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        if exact:
            # Labelled permutations give every distinct ordering the same weight.
            mat = np.asarray(list(permutations(x)), dtype=np.int32)
        else:
            mat = rng.permuted(np.broadcast_to(x, (size, n)), axis=1)
        scores = order_stats(mat, red, cuts, numerator, which)
        for name, vector in scores.items():
            hits[name] += int(np.count_nonzero(vector >= observed[name][0]))
    out = []
    for name, count in hits.items():
        if exact:
            test = {"test": name, "method": "exact conditional permutation",
                    "p": count / draws, "orderings": draws}
        else:
            test = {"test": name, "method": "conditional permutation", **mc_result(count, draws, m)}
        if name == "repeat":
            pairs = int(np.count_nonzero(x[1:] == x[:-1]))
            expected = numerator / n
            test.update(adjacent_matches=pairs, expected_matches=expected,
                        delta_pp=100 * (pairs - expected) / (n - 1))
        else:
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
        out.append(test)
    return out


def adjust(tests, alpha):
    """One Holm family across all eligible segments. Propagate MC tail uncertainty."""
    corrected = holm([r["p"] for r in tests])
    lower, upper = [holm([r.get("mc_tail_ci", [r["p"]] * 2)[i] for r in tests]) for i in (0, 1)]
    for row, p, lo, hi in zip(tests, corrected, lower, upper):
        row["p_holm"] = p
        row["reject_holm"] = p <= alpha
        if lo <= alpha < hi or (p <= alpha) != (hi <= alpha):
            row["decision"] = "borderline_mc"
        else:
            row["decision"] = "signal" if p <= alpha else "inconclusive"


def plan(n, order, requested):
    eligible, skipped = [], {}
    for name in requested:
        if name in ("repeat", "shift") and order == "unknown":
            skipped[name] = "unknown order"
        elif name in ("repeat", "shift") and n < (4 if name == "shift" else 2):
            skipped[name] = "too short"
        else:
            eligible.append(name)
    return eligible, skipped


def audit(groups, profile, args):
    labels = pockets(profile)
    k = len(labels)
    plans = [plan(len(g["values"]), g["order"], args.tests) for g in groups]
    m = sum(len(pair[0]) for pair in plans)
    standard = args.mode == "standard"
    report = {"segments": []}
    if standard:
        load_stats()
        report["design"] = {
            "numpy": np.__version__, "scipy": scipy.__version__, "seed": args.seed,
            "draws": args.draws, "alpha": args.alpha, "family": "Holm across all eligible tests and segments",
            "family_size": m, "requested": args.tests, "calibration": args.calibration,
            "power_scenario": {"one_pocket_p": args.alternative, "others": "uniform remainder",
                               "cutoff": args.alpha / m if m else None,
                               "scope": "first Holm step only; simulated frequency power conditional on calibration"},
            "min_mc_p": 1 / (args.draws + 1), "mc_tail_family_confidence": 0.99,
            "interval_confidence": 1 - args.alpha, "pocket": args.pocket}
    all_tests = []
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
            if "freq" in eligible:
                tests.append(pearson(counts, args, stream(0), stream(1), m))
            if "pocket" in eligible:
                tests.append(pocket_test(by_label[args.pocket], n, k, args, args.alpha / m))
            if "repeat" in eligible or "shift" in eligible:
                tests.extend(permutation(values, counts, labels, eligible, args, stream(2), m))
            segment.update(tests=tests, skipped=skipped)
            all_tests.extend(tests)
        report["segments"].append(segment)
    if standard:
        adjust(all_tests, args.alpha)
        if any("mc_tail_ci" in t for t in all_tests) and 1 / (args.draws + 1) > args.alpha / m:
            report["design"]["warning"] = "MC resolution coarser than first Holm threshold"
        for segment in report["segments"]:
            for test in segment["tests"]:
                if test.get("power_first_step", 1) < 0.8:
                    segment["notes"].append(f"Low sensitivity for {test['test']} at the specified first-step alternative")
                if test["test"] in ("repeat", "shift") and test["decision"] != "inconclusive":
                    segment["notes"].append("Review exchangeability before interpreting iid frequencies and intervals")
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--profile", choices=("eu", "us", "fr"), required=True,
                   help="EU/US full loss on zero or FR La Partage")
    p.add_argument("--mode", choices=("quick", "standard"), default="quick")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--file", type=Path, help="Local, UTF-8 encoded history")
    src.add_argument("--spins", help="Quoted text, e.g. '7 00 0 7'")
    p.add_argument("--format", choices=("txt", "csv", "json", "jsonl"))
    p.add_argument("--unordered", action="store_true", help="Disable order tests")
    p.add_argument("--deduplicate", action="store_true", help="Confirm identical source/event reimports")
    p.add_argument("--source-id")
    p.add_argument("--mechanism", choices=("mechanical", "rng"))
    p.add_argument("--channel", help="For example live")
    p.add_argument("--provenance", help="Source and collection method")
    p.add_argument("--full", action="store_true", help="Show estimates for every pocket")
    p.add_argument("--tests", help="Comma-separated subset of freq,repeat,shift,pocket (STANDARD)")
    p.add_argument("--pocket", help="Pre-specified pocket for one-sided exact test, implies pocket test")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--draws", type=int, default=9999, help="Fixed Monte Carlo size")
    p.add_argument("--alternative", type=float, default=.04, help="One-pocket probability for power only")
    p.add_argument("--calibration", choices=("mc", "auto"), default="mc",
                   help="auto uses asymptotic Pearson when expected count is at least 10")
    p.add_argument("--priors", default="0.5,1,10", help="Symmetric Dirichlet weights per pocket")
    return p


def options(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.format and not args.file:
        p.error("--format requires --file")
    if args.mode == "quick" and (args.tests is not None or args.pocket is not None):
        p.error("--tests and --pocket require --mode standard")
    if args.mode == "standard" and args.file is None and args.spins is None:
        p.error("STANDARD needs a history")
    if args.pocket is not None and args.pocket not in pockets(args.profile):
        p.error("Invalid --pocket for this profile")
    if args.tests is None:
        args.tests = ["pocket"] if args.pocket is not None else list(FAMILIES)
    else:
        args.tests = list(dict.fromkeys(x.strip() for x in args.tests.split(",")))
    if args.pocket is not None and "pocket" not in args.tests:
        args.tests.append("pocket")
    if set(args.tests) - set(FAMILIES + ("pocket",)) or ("pocket" in args.tests and args.pocket is None):
        p.error("Use freq,repeat,shift or pocket with --pocket")
    if not (1e-10 <= args.alpha < 1 and 1 / len(pockets(args.profile)) < args.alternative <= 1):
        p.error("Specify alpha in [1e-10,1) and an alternative above the uniform rate up to 1")
    if not (99 <= args.draws <= 1_000_000 and args.seed >= 0):
        p.error("Use 99 to 1000000 draws and a nonnegative seed")
    try:
        args.priors = list(dict.fromkeys(float(a) for a in args.priors.split(",")))
    except ValueError:
        p.error("Provide positive comma-separated prior weights")
    if not all(1e-8 <= a <= 1e8 for a in args.priors):
        p.error("Prior weights must be between 1e-8 and 1e8")
    return args


def run(args):
    report = {"version": VERSION, "python": platform.python_version(), "mode": args.mode,
              "theory": theory(args.profile), "scope": "offline descriptive or diagnostic analysis"}
    if args.file is None and args.spins is None:
        return report
    if args.file is not None:
        raw = args.file.read_bytes()
        fmt = args.format or args.file.suffix.lower().lstrip(".")
    else:
        raw = args.spins.encode("utf-8")
        fmt = "txt"
    defaults = {key: token(getattr(args, key), key) for key in META if getattr(args, key, None) is not None}
    groups, quality = ingest(read_records(raw, fmt), args.profile, deduplicate=args.deduplicate,
                             unordered=args.unordered, defaults=defaults)
    report["quality"] = dict(quality, sha256=hashlib.sha256(raw).hexdigest(), format=fmt)
    report.update(audit(groups, args.profile, args))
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
