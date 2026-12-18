import json
import subprocess
import sys

import numpy as np

sys.path.insert(0, "tests")
import sector_ref

RING = sector_ref.WHEELS["eu"]
POS = {v: i for i, v in enumerate(RING)}


def case(seed, delta, width, n=1500):
    rng = np.random.default_rng(seed)
    p = np.full(37, 1 / 37)
    mask = np.ones(37, dtype=bool)
    mask[10:10 + width] = False
    p[10:10 + width] += delta
    p[mask] -= width * delta / mask.sum()
    return [RING[i] for i in rng.choice(37, size=n, p=p)]


for delta in (0.01, 0.02, 0.04):
    for width in (3, 5, 7, 9):
        vals = case(7, delta, width)
        counts = np.bincount(np.fromiter((POS[v] for v in vals), dtype=np.int32, count=len(vals)),
                             minlength=37).astype(np.int64)
        mine = sector_ref._scan(counts, len(vals), 37, [3, 5, 7, 9])[0]
        out = subprocess.run([sys.executable, "scripts/analyze.py", "--mode", "standard",
                              "--profile", "eu", "--tests", "sector", "--draws", "99",
                              "--sector-null", "uniform", "--spins", " ".join(vals)],
                             capture_output=True, text=True)
        if out.returncode != 0:
            print(delta, width, "ERROR", out.stderr.strip()[:200])
            continue
        t = json.loads(out.stdout)["segments"][0]["tests"][0]
        ok = abs(mine - t["llr"]) < 1e-6
        print(delta, width, "mine", round(mine, 6), "theirs", round(t["llr"], 6),
              "windows", t["windows"], "MATCH" if ok else "MISMATCH")

