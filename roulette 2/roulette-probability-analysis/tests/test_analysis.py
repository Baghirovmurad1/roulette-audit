"""Run directly for fast tests. Add --calibrate for independent synthetic trials."""
from contextlib import redirect_stderr
import csv
import io
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze as a


def standard(spins, *args):
    return a.run(a.options(["--mode", "standard", "--profile", "eu", "--draws", "399",
                            "--spins", spins, *args]))


def first(spins, *args):
    return standard(spins, *args)["segments"][0]


class Payouts(unittest.TestCase):
    def test_reference_values(self):
        cases = [("eu", "straight", -1/37, 46656/1369),
                 ("eu", "even_money", -1/37, 1368/1369),
                 ("us", "straight", -1/19, 11988/361),
                 ("us", "even_money", -1/19, 360/361),
                 ("us", "first_five", -3/38, 8085/1444),
                 ("fr", "even_money", -1/74, 1341/1369)]
        for profile, name, mean, variance in cases:
            with self.subTest(profile=profile, name=name):
                row = a.theory(profile)["per_unit"][name]
                self.assertAlmostEqual(row["ev"], mean, 14)
                self.assertAlmostEqual(row["variance"], variance, 12)

    def test_full_paytable(self):
        for profile in ("eu", "us", "fr"):
            d = a.theory(profile)["per_unit"]
            self.assertEqual(d["zero_position"]["variance"], 0)
            self.assertEqual(d["zero_position"]["ev"], 0)
            for name in ("straight", "split", "street", "corner", "six_line", "dozen_or_column"):
                self.assertEqual(d[name]["ev_exact"], "-1/19" if profile == "us" else "-1/37")
        self.assertEqual(len(a.RED), 18)
        self.assertFalse(a.RED.intersection({"0", "00"}))

    def test_quick_is_standalone(self):
        result = subprocess.run([sys.executable, "-B", "-S", a.__file__, "--profile", "us",
                                 "--spins", "0 00 17 17"], capture_output=True, check=True)
        counts = json.loads(result.stdout)["segments"][0]["counts"]
        self.assertEqual((counts["0"], counts["00"], counts["17"]), (1, 1, 2))


class Imports(unittest.TestCase):
    def test_bom_cyrillic_spaces_all_formats(self):
        examples = {"txt": "7, 00; 0\n7 7", "csv": "outcome\r\n7\r\n00\r\n0\r\n7\r\n7\r\n",
                    "json": '[7,"00",0,7,{"outcome":"7"}]',
                    "jsonl": '7\n{"outcome":"00"}\n0\n7\n7'}
        manual = a.run(a.options(["--profile", "us", "--spins", "7 00 0 7 7"]))
        with tempfile.TemporaryDirectory(prefix="Проверка ") as folder:
            for fmt, text in examples.items():
                with self.subTest(fmt=fmt):
                    path = Path(folder) / ("История стола." + fmt)
                    path.write_bytes(text.encode("utf-8-sig"))
                    report = a.run(a.options(["--profile", "us", "--file", str(path)]))
                    self.assertEqual(report["segments"], manual["segments"])
                    self.assertEqual(len(report["quality"]["sha256"]), 64)

    def test_invalid_records(self):
        for item in ("00", "01", "37", -1, None, True, 7.0, "", "7.0", {"x": 7},
                     {"outcome": 2, "profile": "us"}, {"outcome": 0, "sequence": -2},
                     {"outcome": 7, "wheel_id": "w", "rng_id": "r"},
                     {"outcome": 8, "wheel_id": "w", "mechanism": "rng"}):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, "Record 1"):
                a.ingest([item], "eu")

    def test_reject_ambiguous_encodings(self):
        for fmt, raw in [("txt", b"1,,2"), ("txt", b""), ("json", b'[{"outcome":1,"outcome":2}]'),
                         ("jsonl", b'1\n\n2'), ("json", b"[NaN]"), ("csv", b"outcome,outcome\n2,3"),
                         ("csv", b"outcome,x\n7"), ("csv", b"outcome\n1\n\n3")]:
            with self.subTest(fmt=fmt), self.assertRaises((ValueError, csv.Error)):
                a.ingest(a.read_records(raw, fmt), "eu")

    def test_semicolon_csv_and_sequence_gap(self):
        data = b"outcome;sequence;wheel_id\n5;1;A\n5;2;A\n6;5;A\n6;6;B\n"
        groups, quality = a.ingest(a.read_records(data, "csv"), "eu")
        self.assertEqual([g["values"] for g in groups], [["5", "5"], ["6"], ["6"]])
        self.assertEqual([b["reason"] for b in quality["breaks"]], ["sequence_gap", "metadata_change"])

    def test_reimports_require_evidence(self):
        item = {"event_id": "1", "source_id": "a", "outcome": "0"}
        with self.assertRaisesRegex(ValueError, "reimport"):
            a.ingest([item, item], "eu")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            a.ingest([item, dict(item, outcome="2")], "eu", deduplicate=True)
        with self.assertRaisesRegex(ValueError, "requires"):
            a.ingest([{"event_id": "id", "outcome": 1}], "eu")
        rows = [item, item, dict(item, event_id="2"), dict(item, source_id="b")]
        groups, q = a.ingest(rows, "eu", deduplicate=True)
        self.assertEqual(q["accepted"], 3)
        self.assertEqual(q["confirmed_reimports_removed"], [{"record": 2, "same_as": 1}])
        self.assertEqual(groups[0]["values"], ["0", "0"])
        self.assertEqual(len(groups), 2)

    def test_time_and_sequence_checks(self):
        base = {"timestamp": "2026-01-01T00:00:00Z", "outcome": 1}
        with self.assertRaises(ValueError):
            a.ingest([base, dict(base, timestamp="2026-01-01T02:00:00+04:00")], "eu")
        with self.assertRaises(ValueError):
            a.ingest([dict(base, timestamp="2026-01-01T00:00:00")], "eu")
        with self.assertRaises(ValueError):
            a.ingest([base, base], "eu")
        with self.assertRaises(ValueError):
            a.ingest([dict(base, sequence=2), dict(base, sequence=1)], "eu")
        rows = [dict(base, sequence=i) for i in (1, 2)]
        groups, _ = a.ingest(rows, "eu")
        self.assertEqual(len(groups), 1)

    def test_no_merging_across_conditions(self):
        for key in a.META:
            with self.subTest(key=key):
                groups, _ = a.ingest([{key: i, "outcome": 7} for i in ["A", "B", "A"]], "eu")
                self.assertEqual(len(groups), 3)

    def test_error_exit_code(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            code = a.main(["--profile", "eu", "--spins", "1 2 00"])
        self.assertEqual(code, 2)
        self.assertIn("Record 3", json.loads(buf.getvalue())["error"])


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.load_stats()

    def test_holm_known_answers(self):
        self.assertEqual(a.holm([]), [])
        self.assertEqual(a.holm([.01, .04, .03, .20]), [.04, .09, .09, .20])
        self.assertEqual(a.holm([.02, .02, .99]), [.06, .06, .99])

    def test_exact_against_unique_permutations(self):
        # Unique assignments with ties. Independent fractional statistics.
        for text in ["1 1 2 2", "1 2 2 2 3 1", "0 0 1 2 3 4 1"]:
            seq = text.split()
            n = len(seq)
            def stats(row):
                r = sum(u == v for u, v in zip(row, row[1:]))
                q = sum(1 for v in row if v in {"1", "3"}) / n
                s = max(abs(sum(v in {"1", "3"} for v in row[:i]) - q*i)
                        for i in (n//4, n//2, 3*n//4))
                return r, s
            all_scores = [stats(x) for x in set(itertools.permutations(seq))]
            expected = sum(v[0] for v in all_scores) / len(all_scores)
            r, s = stats(seq)
            rep, shift = first(text, "--tests", "repeat,shift")["tests"]
            self.assertEqual(rep["orderings"], math.factorial(n))
            self.assertAlmostEqual(rep["expected_matches"], expected)
            self.assertAlmostEqual(rep["p"], sum(abs(x-expected) >= abs(r-expected)-1e-10
                                                 for x, _ in all_scores) / len(all_scores))
            self.assertAlmostEqual(shift["p"], sum(y >= s-1e-10 for _, y in all_scores) / len(all_scores))

    def test_invalid_design(self):
        for flags in (["--tests", "pocket"], ["--pocket", "00"], ["--draws", "0"],
                      ["--alpha", "nan"], ["--alternative", "0.01"], ["--priors", "-1"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                standard("7 7", *flags)

    def test_power_binomial(self):
        seg = first("1 " * 37 + "0 " * 963, "--pocket", "1")
        t, = seg["tests"]
        self.assertEqual(t["critical_hits_first_step"], 37)
        self.assertAlmostEqual(t["p"], .037168933547635, places=12)
        self.assertAlmostEqual(t["power_first_step"], .708075790532229, places=12)

    def test_bayesian_and_simultaneous_intervals(self):
        seg = first("7 " * 40 + "0 " * 960, "--full", "--pocket", "7", "--priors", ".5,1,10,100")
        pockets = seg["estimates"]["pockets"]
        for a0 in ("0.5", "1.0", "10.0", "100.0"):
            self.assertAlmostEqual(sum(row["posterior_by_pseudocount"][a0]["mean"]
                                       for row in pockets.values()), 1)
        cases = pockets["7"]["posterior_by_pseudocount"]
        self.assertAlmostEqual(cases["1.0"]["mean"], 41/1037)
        self.assertAlmostEqual(cases["1.0"]["credible"][0], .02854692, places=7)
        self.assertLess(cases["100.0"]["mean"], cases["1.0"]["mean"])
        self.assertEqual(pockets["3"]["simultaneous_ci"][0], 0)

    def test_reproducible_and_positive_mc(self):
        text = "7 " * 24 + "2 " * 16
        r = standard(text, "--seed", "688")
        self.assertEqual(r, standard(text, "--seed", "688"))
        for t in r["segments"][0]["tests"]:
            self.assertGreaterEqual(t["p"], 1/400)
            self.assertGreaterEqual(t["p_holm"], t["p"])
            self.assertIn("mc_tail_ci", t)

    def test_tiny_exact_multinomial(self):
        for spins, expected in [("0", 1), ("1 0", 1), ("2 2", 1/37)]:
            t, = first(spins, "--tests", "freq")["tests"]
            self.assertEqual(t["p"], expected)
            self.assertEqual(t["method"], "exact multinomial")
        self.assertAlmostEqual(t["power_first_step"], .04**2 + .96**2 / 36)

    def test_us_double_zero_is_its_own_target(self):
        r = first("00 00 00 0 0", "--profile", "us", "--pocket", "00")
        test, = r["tests"]
        self.assertEqual(test["hits"], 3)
        self.assertEqual(r["counts"]["0"], 2)
        self.assertEqual(r["estimates"]["pockets"]["00"]["count"], 3)

    def test_sparse_and_dense_calibration(self):
        self.assertIn("Monte Carlo", first("0 1 0", "--calibration", "auto")["tests"][0]["method"])
        text = " ".join(map(str, list(range(37))*10))
        t, = first(text, "--tests", "freq", "--calibration", "auto")["tests"]
        self.assertEqual((t["x2"], t["p"], t["cohen_w"]), (0, 1, 0))
        self.assertIn("asymptotic", t["method"])

    def test_gaps_and_holm_family(self):
        args = a.options(["--mode", "standard", "--profile", "eu", "--spins", "0", "--draws", "199"])
        rows = [{"outcome": 1, "sequence": i} for i in (1, 2, 3, 4, 8)]
        groups, _ = a.ingest(rows, "eu")
        res = a.audit(groups, "eu", args)
        self.assertEqual(res["design"]["family_size"], 4)
        self.assertEqual(len(res["segments"][1]["tests"]), 1)
        self.assertEqual(res["segments"][0]["tests"][1]["adjacent_matches"], 3)

    def test_unordered(self):
        seg = first("2 3 4 5 6", "--unordered")
        self.assertEqual(set(seg["skipped"]), {"repeat", "shift"})
        self.assertEqual([t["test"] for t in seg["tests"]], ["freq"])
        seg = first("2", "--tests", "repeat,shift")
        self.assertEqual(seg["tests"], [])

    def test_borderline_is_reported(self):
        cases = [{"p": .045, "mc_tail_ci": [.038, .052]}]
        a.adjust(cases, .05)
        self.assertEqual(cases[0]["decision"], "borderline_mc")

    def test_injected_effects(self):
        rep, = first(" ".join([str(i) for i in range(20) for _ in range(5)]),
                     "--tests", "repeat")["tests"]
        self.assertEqual(rep["decision"], "signal")
        shift, = first("1 " * 80 + "2 " * 80, "--tests", "shift")["tests"]
        self.assertEqual(shift["decision"], "signal")
        self.assertEqual(shift["exploratory_cut_after"], 80)
        self.assertEqual(shift["red_after_minus_before_pp"], -100)
        freq, = first("7 " * 100, "--tests", "freq")["tests"]
        self.assertEqual(freq["decision"], "signal")

    def test_degenerate_events(self):
        repeat, shift = first("00 " * 12, "--profile", "us", "--tests", "repeat,shift")["tests"]
        self.assertEqual((repeat["p"], shift["p"]), (1, 1))
        self.assertIsNone(shift["exploratory_cut_after"])


def calibrate(trials=200, draws=599, seed=731509):
    """Independent smoke check, not a power guarantee. Count raw Holm decisions."""
    a.load_stats()
    np = a.np
    labels = a.pockets("eu")
    red = np.array([i for i, v in enumerate(labels) if v in a.RED])
    rest = np.array([i for i, v in enumerate(labels) if v not in a.RED])
    cfg = a.options(["--profile", "eu", "--mode", "standard", "--spins", "1", "--draws", str(draws)])
    print(json.dumps({"seed": seed, "trials_per_case": trials, "draws": draws,
                      "columns": ["freq", "repeat", "shift", "any", "any_stable"]}), flush=True)
    for j, case in enumerate(("uniform", "p04", "copy02", "red_shift", "p06", "short_uniform", "short_p06")):
        rng = np.random.default_rng([seed, j])
        n = 80 if case.startswith("short") else 1000
        cfg.alternative = .06 if case.endswith("p06") else .04
        counts = np.zeros(5, dtype=int)
        for trial in range(trials):
            if case == "red_shift":
                prob = 18/37 + np.repeat([.06, -.06], n//2)
                x = np.where(rng.random(n) < prob, rng.choice(red, n), rng.choice(rest, n))
            elif case.endswith(("p04", "p06")):
                q = cfg.alternative
                x = rng.choice(37, size=n, p=[q] + [(1-q)/36]*36)
            else:
                x = rng.integers(37, size=n)
                if case == "copy02":
                    for pos in np.flatnonzero(rng.random(n-1) < .02) + 1:
                        x[pos] = x[pos-1]
            cfg.seed = seed + 1 + j * trials + trial
            group = {"values": [labels[i] for i in x], "metadata": {}, "order": "as_supplied"}
            results = a.audit([group], "eu", cfg)["segments"][0]["tests"]
            reject = [r["reject_holm"] for r in results]
            counts += reject + [any(reject), any(r["decision"] == "signal" for r in results)]
        print(json.dumps({case: counts.tolist()}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--calibrate"]:
        calibrate()
    else:
        unittest.main()
