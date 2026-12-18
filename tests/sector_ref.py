"""Sector (arc) scan statistic over the physical wheel ring.

Bias from a table slant or a worn fret is contiguous: a run of neighbouring
pockets becomes more likely, not a single one. The omnibus chi-square test
spreads its power over 36 degrees of freedom and is blind to that shape.

Null: the multiset of pocket counts is held fixed and only its arrangement on
the ring varies. The test is therefore about contiguity, not about the marginal
frequencies -- a single hot pocket is the business of the freq test. Because the
statistic depends on the counts alone, the permutation is over ring positions,
not over the temporal order of the sequence.
"""
import numpy as np

WHEELS = {
    "eu": ("0", "32", "15", "19", "4", "21", "2", "25", "17", "34", "6", "27",
           "13", "36", "11", "30", "8", "23", "10", "5", "24", "16", "33", "1",
           "20", "14", "31", "9", "22", "18", "29", "7", "28", "12", "35", "3", "26"),
    "us": ("0", "28", "9", "26", "30", "11", "7", "20", "32", "17", "5", "22",
           "34", "15", "3", "24", "36", "13", "1", "00", "27", "10", "25", "29",
           "12", "8", "19", "31", "18", "6", "21", "33", "16", "4", "23", "35", "14", "2"),
}


def widths_for(n, k, widths=(3, 5, 7, 9)):
    """Drop widths too narrow to carry three expected hits inside."""
    return [w for w in widths if w < k and n * w / k >= 3]


def _arc_idx(start, width, k):
    return [(start + i) % k for i in range(width)]


def _arc(ring, start, width):
    return [ring[i] for i in _arc_idx(start, width, len(ring))]


def _scan(counts, n, k, widths):
    """Max multinomial GLR over every arc of every width. Returns (llr, width, start)."""
    best, best_w, best_s = -1.0, 0, 0
    for w in widths:
        mu = n * w / k
        ext = np.concatenate([counts, counts[:w - 1]])
        inside = np.convolve(ext, np.ones(w, dtype=np.int64), "valid").astype(float)
        outside = n - inside
        with np.errstate(divide="ignore", invalid="ignore"):
            llr = np.where(inside > 0, inside * np.log(inside / mu), 0.0)
            llr = llr + np.where(outside > 0, outside * np.log(outside / (n - mu)), 0.0)
        j = int(np.argmax(llr))
        if llr[j] > best:
            best, best_w, best_s = float(llr[j]), w, j
    return best, best_w, best_s


def sector_test(values, profile, rng, draws, widths=(3, 5, 7, 9)):
    """Scan over all arcs. One test per segment, whatever the number of widths."""
    ring = WHEELS[profile]
    k, n = len(ring), len(values)
    pos = {v: i for i, v in enumerate(ring)}
    counts = np.bincount(np.fromiter((pos[v] for v in values), dtype=np.int32, count=n),
                         minlength=k).astype(np.int64)
    used = widths_for(n, k, widths)
    if not used:
        return None
    observed, w, start = _scan(counts, n, k, used)
    hits = 0
    for _ in range(draws):
        if _scan(rng.permutation(counts), n, k, used)[0] >= observed:
            hits += 1
    inside = int(counts[_arc_idx(start, w, k)].sum())
    return {"test": "sector",
            "method": "conditional permutation of counts over the ring, multinomial GLR scan",
            "p": (hits + 1) / (draws + 1), "extreme_draws": hits,
            "widths": used, "arc_width": w, "arc_start": ring[start],
            "arc_pockets": _arc(ring, start, w),
            "inside": inside, "expected_inside": n * w / k,
            "delta_pp": 100 * (inside / w - 1 / k),
            "exploratory_arc": True}


def arc_test(values, profile, start, width, rng, draws):
    """One pre-specified arc: single test, higher power than the scan."""
    ring = WHEELS[profile]
    k, n = len(ring), len(values)
    if start not in ring:
        raise ValueError(f"unknown pocket {start!r}")
    arc = set(_arc(ring, ring.index(start), width))
    inside = sum(1 for v in values if v in arc)
    mu = n * width / k
    llr = 0.0
    if inside not in (0, n):
        llr = inside * np.log(inside / mu) + (n - inside) * np.log((n - inside) / (n - mu))
    hits = 0
    for _ in range(draws):
        c = sum(1 for v in rng.permutation(len(values))[:inside] if values[v] in arc)
        if c >= inside:
            hits += 1
    return {"test": "arc", "method": "conditional permutation of the sequence, fixed arc",
            "p": (hits + 1) / (draws + 1), "extreme_draws": hits,
            "arc_width": width, "arc_start": start, "arc_pockets": sorted(arc),
            "inside": inside, "expected_inside": mu,
            "delta_pp": 100 * (inside / width - 1 / k), "llr": float(llr),
            "exploratory_arc": False}
