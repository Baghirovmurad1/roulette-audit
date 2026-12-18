"""Run directly for fast tests. Add --calibrate for independent synthetic trials."""
from contextlib import redirect_stderr
import csv
import io
import itertools
import json
import math
from fractions import Fraction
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
        red_labels = set("1 3 5 7 9 12 14 16 18 19 21 23 25 27 30 32 34 36".split())
        for text in ["1 1 2 2", "1 2 2 2 3 1", "0 0 1 2 3 4 1", "00 1 0 2 00 1",
                     "2 2 2 2", "7 7 8 2 3", "33 32 35 36 36 0 00"]:
            seq = text.split()
            n = len(seq)
            def stats(row):
                r = sum(u == v for u, v in zip(row, row[1:]))
                def red(v):
                    return v in red_labels
                q = Fraction(sum(map(red, row)), n)
                s = max(abs(sum(map(red, row[:i])) - q*i) for i in (n//4, n//2, 3*n//4))
                return r, s
            all_scores = [stats(x) for x in set(itertools.permutations(seq))]
            expected = Fraction(sum(v[0] for v in all_scores), len(all_scores))
            r, s = stats(seq)
            rep, shift = first(text, "--tests", "repeat,shift", "--profile", "us" if "00" in seq else "eu")["tests"]
            self.assertEqual(rep["orderings"], math.factorial(n))
            self.assertAlmostEqual(rep["expected_matches"], expected)
            self.assertAlmostEqual(rep["p"], sum(abs(x-expected) >= abs(r-expected)
                                                 for x, _ in all_scores) / len(all_scores))
            self.assertAlmostEqual(shift["p"], sum(y >= s for _, y in all_scores) / len(all_scores))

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
            self.assertGreaterEqual(t["p_adjusted"], t["p"])
            self.assertIn("mc_tail_ci", t)

    def test_tiny_exact_multinomial(self):
        for spins, expected in [("0", 1), ("1 0", 1), ("2 2", 1/37)]:
            t, = first(spins, "--tests", "freq")["tests"]
            self.assertEqual(t["p"], expected)
            self.assertEqual(t["method"], "exact multinomial")
        self.assertAlmostEqual(t["power"]["point"]["estimate"], .04**2 + .96**2 / 36)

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


class Research(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.load_stats()
        global d, np
        d, np = a.d, a.np

    def test_rim_labels(self):
        for k, profile in [(37, "eu"), (38, "us")]:
            self.assertCountEqual(d.rim(k), a.pockets(profile))
        self.assertEqual(d.arc(d.EU, "3", 5), ("3", "26", "0", "32", "15"))
        self.assertEqual(d.arc(d.US, "1", 3), ("1", "00", "27"))

    def test_scan_bruteforce_and_rotation(self):
        for k in (37, 38):
            rng = np.random.default_rng(k)
            x = rng.multinomial(170, [1/k]*k, size=6)
            for v, got in zip(x, d.scan_scores(x)):
                brute = 0
                for w in (3, 5, 7, 9):
                    for i in range(k):
                        p = sum(v[(i+j)%k] for j in range(w))/170
                        if p > w/k:
                            brute = max(brute, 170*a.stats.entropy([p, 1-p], [w/k, 1-w/k]))
                self.assertAlmostEqual(float(got), brute, places=8)
                self.assertEqual(got, d.scan_scores(np.roll(v, 9))[0])

    def test_cross_zero_arc(self):
        row, = first("3 26 0 32 15 " * 40, "--tests", "sector")["tests"]
        self.assertEqual(row["windows"], 148)
        self.assertEqual(row["exploratory_arc"], ["3", "26", "0", "32", "15"])
        self.assertEqual(row["decision"], "signal")
        self.assertEqual(row["hits"], 200)

    def test_spatial_label_null(self):
        row, = first("7 " * 100, "--tests", "sector", "--sector-null", "labels")["tests"]
        self.assertEqual(row["p"], 1)
        row, = first("1 00 27 " * 25, "--tests", "sector", "--profile", "us")["tests"]
        self.assertEqual(row["windows"], 152)
        self.assertEqual(row["exploratory_arc"], ["1", "00", "27"])

    def test_power_divergence_against_scipy(self):
        for lam in (-.99, -.5, 0., 2/3, 1., 2.):
            x = np.array([1, 2, 3, 8, 13])
            expected = a.stats.power_divergence(x, lambda_=lam).statistic
            self.assertAlmostEqual(float(d.divergence(x, lam)), expected, places=8)
            self.assertEqual(d.divergence(x, lam), d.divergence(x[::-1], lam))
            self.assertTrue(math.isfinite(d.divergence([0, 0, 3], lam)))

    def test_divergence_default_and_alias(self):
        t, = first("1 1 7", "--tests", "freq")["tests"]
        self.assertEqual(t["lambda"], 2/3)
        x = first("1 1 7", "--tests", "freq", "--lambda", "1", "--alternative", ".05")
        y = first("1 1 7", "--tests", "freq", "--lambda", "1", "--point-p", ".05")
        self.assertEqual(x, y)
        self.assertAlmostEqual(x["tests"][0]["statistic"], x["tests"][0]["x2"])

    def test_scenario_constants(self):
        for w, expected in [(1, 6.4), (5, 36)]:
            probs = np.asarray(d.alternative(37, w, .04))
            self.assertAlmostEqual(sum(probs), 1)
            self.assertAlmostEqual(d.noncentrality(1000, 37, w, .04), expected)
            self.assertAlmostEqual(37000 * sum((probs-1/37)**2), expected)

    def test_stepdown_joint_ties_and_monotonicity(self):
        bank = np.array([[4, 1], [0, 2], [1, 5], [0, 0]], float)
        pilot = np.array([[0, 0], [1, 1]], float)
        pv, _ = d.stepdown_maxT(np.array([4, 2]), bank, pilot)
        np.testing.assert_allclose(pv, [.6, .6])
        pv, _ = d.stepdown_maxT(np.array([4, 4]), bank, pilot, exact=True)
        np.testing.assert_allclose(pv, [.5, .5])
        pv, _ = d.stepdown_maxT(np.array([4, 1]), bank, pilot)
        np.testing.assert_allclose(pv, [.6, .8])

    def test_weighted_bonferroni(self):
        r = standard("1 2 3 5 6 7 9 1 2 3", "--tests", "freq,sector,repeat,shift", "--pocket", "7")
        rows = r["segments"][0]["tests"]
        self.assertEqual(len(rows), 5)
        for row in rows:
            if row["test"] == "pocket":
                self.assertEqual(row["block_weight"], .2)
            else:
                self.assertEqual(row["block_weight"], .4)
                self.assertGreaterEqual(row["p_maxT"], row["p"])
            self.assertGreaterEqual(row["p_adjusted"], row["p"])

    def test_legacy_holm(self):
        r = first("1 2 3 4 5 6 7 8 9", "--adjust", "holm")["tests"]
        self.assertEqual([t["p_holm"] for t in r], a.holm([t["p"] for t in r]))

    def test_tost_exact_boundaries(self):
        for k, n, margin in [(37, 21100, .5), (38, 6000, 1), (37, 83, .25)]:
            lo, hi = d.acceptance(n, k, margin, .05)
            for x in [lo-1, lo, hi, hi+1]:
                test = (a.stats.binom.sf(x-1, n, 1/k-margin/100) <= .05 and
                        a.stats.binom.cdf(x, n, 1/k+margin/100) <= .05)
                self.assertEqual(lo <= x <= hi, test)

    def test_tost_needs_evidence(self):
        for count, wanted in [(5, False), (1000, True)]:
            t = d.equivalence([count]*37, .5, .05)
            self.assertEqual(t["p"] <= .05, wanted)
        t = d.equivalence([900, 1100]+[1000]*35, .2, .05)
        self.assertGreater(t["p"], .05)

    def test_winner_split(self):
        hold = first("3 3 3 7 7 7 7 7", "--winner", "--tests", "freq")["winner"]
        self.assertEqual(hold["selected_on_prefix"], "3")
        self.assertEqual(hold["full_sample_winner"], "7")
        self.assertEqual(hold["validation_hits"], 0)
        self.assertEqual(hold["conditional_holdout_ci"][0], 0)

    def test_dirichlet_tree(self):
        x = first("3 26 0 32 15 1", "--hierarchy", "--arc-start", "3")["hierarchy"]
        self.assertAlmostEqual(sum(x["posterior_mean"].values()), 1)
        self.assertEqual(x["branches"]["arc"]["hits"], 5)
        self.assertAlmostEqual(sum(x["posterior_mean"][v] for v in x["fixed_arc"]), 10/43)

    def test_exact_arl_and_threshold(self):
        self.assertAlmostEqual(d.arl(1, 1, 1, .2), 5)
        self.assertAlmostEqual(d.arl(2, 1, 1, .5), 6)
        x = d.calibrate_cusum(5/37, .20, 1000)
        self.assertGreaterEqual(x["arl0"], 1000)
        self.assertLess(x["arl1"], x["arl0"])
        self.assertLess(d.arl(x["threshold"]-1, x["up"], x["down"], 5/37), 1000)

    def test_finite_alarm_probability(self):
        cfg = {"up": 1, "down": 1, "threshold": 2}
        self.assertAlmostEqual(d.alarm_probability(cfg, .5, 1), 0)
        self.assertAlmostEqual(d.alarm_probability(cfg, .5, 2), .25)
        self.assertAlmostEqual(d.alarm_probability(cfg, .5, 3), .375)

    def test_cusum_prefix_and_reset(self):
        flags = ["--cusum", "--arc-start", "0", "--tests", "freq"]
        a1 = first("0 " * 24, *flags)["cusum"]
        a2 = first("0 " * 24 + "1 " * 36, *flags)["cusum"]
        self.assertEqual(a1["first_alarm_spin_in_segment"], 7)
        self.assertEqual(a1["first_alarm_spin_in_segment"], a2["first_alarm_spin_in_segment"])
        self.assertEqual(a2["end_grid"], 84)
        items, _ = a.ingest([{"outcome": 0, "sequence": i} for i in (1,2,3,4,6,7,8,9)], "eu")
        opt = a.options(["--profile", "eu", "--mode", "standard", "--spins", "1", "--draws", "99", *flags])
        result = a.audit(items, "eu", opt)
        self.assertTrue(all(x["cusum"]["first_alarm_spin_in_segment"] is None for x in result["segments"]))

    def test_decrease_and_unknown_order(self):
        flags = ["--cusum", "--cusum-p", ".01", "--arc-start", "0", "--winner", "--tests", "repeat"]
        seg = first("1 " * 200, *flags)
        self.assertEqual(seg["cusum"]["direction"], "decrease")
        self.assertIsNotNone(seg["cusum"]["first_alarm_spin_in_segment"])
        self.assertEqual(set(first("1 2", *flags, "--unordered")["skipped"]), {"winner", "repeat", "cusum"})

    def test_planning_design(self):
        opt = a.options(["--profile", "eu", "--mode", "plan", "--sizes", "100,21100", "--draws", "199",
                         "--margin-pp", "0.5"])
        low, high = a.run(opt)["planning"]["sizes"]
        self.assertFalse(low["tost"]["feasible"])
        self.assertGreater(high["tost"]["guaranteed_power_bound"], .80)
        self.assertEqual(high["tost"]["per_pocket_counts"], [501, 633])
        self.assertEqual(set(high["scan_power"]), {"3", "5", "7", "9"})

    def test_invalid_extensions(self):
        for flags in (["--tests", "tost"], ["--margin-pp", "3"], ["--lambda", "-1"],
                      ["--sector-p", ".25"], ["--cusum"], ["--hierarchy"], ["--lambda", "1/00"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                standard("1 2", *flags)

    def test_v3_compact_freq_and_minp(self):
        counts = [30] * 37
        for i in range(5):
            counts[i] = 2
        both_scores, loc = d.scan_scores(counts, detail=True, side="both")
        self.assertEqual(loc[3], "deficit")
        self.assertGreater(float(both_scores[0]), 20.0)

        rng = np.random.default_rng(12345)
        theta = 2 * math.pi * np.arange(37) / 37
        probs = np.exp(0.55 * np.cos(4 * theta))
        probs /= probs.sum()
        spins = " ".join(rng.choice(d.EU, size=1000, p=probs))
        seg = first(spins, "--freq-profile", "compact", "--adjust", "minp", "--draws", "299")
        by_name = {t["test"]: t for t in seg["tests"]}
        self.assertTrue(set(a.FREQ_PROFILES["compact"]).issubset(by_name))
        self.assertIn("p_minP", by_name["harmonics"])
        self.assertEqual(by_name["harmonics"]["dominant_order"], 4)
        self.assertTrue(by_name["harmonics"]["reject_adjusted"])

    def test_v3_order_extended_diagnostics(self):
        rng = np.random.default_rng(2026)
        idx = rng.integers(0, 37, size=800)
        for t in range(2, 800):
            if rng.random() < 0.25:
                idx[t] = idx[t - 2]
        spins = " ".join(d.EU[i] for i in idx)
        seg = first(spins, "--tests", "repeat,shift,lags,disp,dist_shift,mi", "--adjust", "minp", "--draws", "299")
        by_name = {t["test"]: t for t in seg["tests"]}
        self.assertTrue(by_name["lags"]["reject_adjusted"])
        self.assertEqual(by_name["lags"]["exploratory_lag"], 2)
        self.assertFalse(by_name["repeat"]["reject_adjusted"])

        c = [3, 5, 0, 2] + [1] * 33
        n = sum(c)
        exp = a._disp_expected(c, n)
        self.assertAlmostEqual(float(exp.sum()), n - 1, places=10)

    def test_v3_sequential_eprocess_edetector_changepoint(self):
        rng = np.random.default_rng(909)
        p_arc = d.alternative(37, 5, 0.06)
        seq = list(rng.choice(d.EU, size=600)) + list(rng.choice(d.EU, size=400, p=p_arc))
        seg = first(" ".join(seq), "--tests", "freq", "--eprocess", "--edetector", "--changepoint",
                    "--e-family", "combined", "--arl", "1000", "--draws", "199")
        self.assertIsNotNone(seg["eprocess"]["first_alarm_spin_in_segment"])
        self.assertIsNotNone(seg["edetector"]["first_alarm_spin_in_segment"])
        self.assertGreater(seg["edetector"]["first_alarm_spin_in_segment"], 600)
        self.assertGreater(seg["changepoint"]["single_split_log_bf10"], 5.0)
        self.assertLessEqual(abs(seg["changepoint"]["exploratory_map_split_after"] - 600), 60)

        u = first("1 2 3 4 5", "--tests", "freq", "--unordered", "--eprocess", "--edetector", "--changepoint")
        self.assertTrue({"eprocess", "edetector", "changepoint"}.issubset(u["skipped"]))

    def test_v3_circular_model_and_newey_west(self):
        rng = np.random.default_rng(777)
        theta = 2 * math.pi * np.arange(37) / 37
        probs = np.exp(0.55 * np.cos(2 * theta))
        probs /= probs.sum()
        spins = " ".join(rng.choice(d.EU, size=1000, p=probs))
        seg = first(spins, "--tests", "freq", "--circular-model", "--circular-order", "4", "--holdout-frac", "0.2")
        cm = seg["circular_model"]
        self.assertEqual(cm["full_sample_best_bic_order"], 2)
        val = cm["chronological_validation"]
        self.assertEqual(val["status"], "completed")
        self.assertTrue(val["paired_log_loss_vs_uniform"]["improves"])
        self.assertTrue(val["paired_brier_vs_uniform"]["improves"])

        nw = d._newey_west_mean_ci(np.array([1.0, 2.0, 1.5, 2.5, 1.0, 2.0]), alpha=0.05, bandwidth=1)
        self.assertGreater(nw["se_hac"], 0.0)
        self.assertEqual(nw["bandwidth"], 1)

    def test_v3_rect_multinomial_and_frey_equivalence(self):
        self.assertAlmostEqual(d._rect_multinomial_prob(2, 3, 0.5, 0, 1), 0.625, places=13)
        self.assertAlmostEqual(d._rect_multinomial_prob(3, 3, 1 / 3, 1, 1), 2 / 9, places=13)
        self.assertEqual(d._rect_multinomial_prob(5, 3, 1 / 3, 0, 1), 0.0)

        counts = [100] * 37
        m_res = d.equivalence(counts, 1.0, 0.05, method="marginal")
        f_res = d.equivalence(counts, 1.0, 0.05, method="frey")
        self.assertLessEqual(f_res["p"], m_res["p"])
        self.assertAlmostEqual(m_res["p_frey_exact"], f_res["p"], places=12)

        ml, mh = d.acceptance(20000, 37, 0.5, 0.05)
        fl, fh, f_size = d.frey_acceptance(20000, 37, 0.5, 0.05)
        self.assertLessEqual(fl, int(ml))
        self.assertGreaterEqual(fh, int(mh))
        self.assertLessEqual(f_size, 0.05 + 1e-12)
        self.assertGreater(d._rect_multinomial_prob(20000, 37, 1 / 37, fl, fh),
                           d._rect_multinomial_prob(20000, 37, 1 / 37, int(ml), int(mh)))

        spins = " ".join(d.EU * 150)
        t_f, = first(spins, "--tests", "tost", "--margin-pp", "1.0", "--tost-method", "frey")["tests"]
        self.assertEqual(t_f["tost_method"], "frey")
        self.assertEqual(t_f["decision"], "equivalent")
        opt = a.options(["--profile", "eu", "--mode", "plan", "--sizes", "18000", "--margin-pp", "0.5", "--draws", "199"])
        row = a.run(opt)["planning"]["sizes"][0]
        self.assertGreaterEqual(row["frey_exact_power"]["exact_power"], row["tost_exact_power"])
        self.assertLessEqual(row["frey_exact_power"]["boundary_size"], 0.05 + 1e-12)

    def test_v3_reconcile_atomic_tokens_swaps_and_shifts(self):
        opt = a.options(["--profile", "us", "--mode", "reconcile",
                         "--spins", "0 7 19 25", "--compare-spins", "00 17 19 25"])
        rec = a.run(opt)["reconciliation"]
        aln = rec["sequence_alignment"]
        self.assertTrue(aln["exact"])
        self.assertEqual(aln["levenshtein_distance"], 2)
        self.assertEqual(aln["hamming_distance"], 2)
        self.assertEqual(aln["operations"]["substitutions"], 2)
        self.assertEqual(aln["operations"]["matches"], 2)

        opt2 = a.options(["--profile", "eu", "--mode", "reconcile",
                          "--spins", "0 32 15 19 4", "--compare-spins", "0 15 32 19 4"])
        rec2 = a.run(opt2)["reconciliation"]
        self.assertTrue(rec2["histogram"]["identical"])
        self.assertEqual(rec2["sequence_alignment"]["levenshtein_distance"], 2)
        self.assertEqual(rec2["sequence_alignment"]["damerau_osa_distance"], 1)
        self.assertEqual(rec2["sequence_alignment"]["estimated_adjacent_transpositions"], 1)

        base = list(d.EU[:20])
        shifted = base[2:]
        opt3 = a.options(["--profile", "eu", "--mode", "reconcile",
                          "--spins", " ".join(base), "--compare-spins", " ".join(shifted)])
        rec3 = a.run(opt3)["reconciliation"]
        self.assertEqual(rec3["sequence_alignment"]["levenshtein_distance"], 2)
        self.assertEqual(rec3["sequence_alignment"]["operations"]["deletions"], 2)
        self.assertEqual(rec3["sequence_alignment"]["best_constant_offset"]["compare_minus_primary_lag"], -2)
        self.assertEqual(rec3["sequence_alignment"]["best_constant_offset"]["match_rate"], 1.0)

        opt4 = a.options(["--profile", "eu", "--mode", "reconcile", "--unordered",
                          "--spins", "1 2 3", "--compare-spins", "3 2 1"])
        rec4 = a.run(opt4)["reconciliation"]
        self.assertEqual(rec4["sequence_alignment"]["status"], "skipped")
        self.assertTrue(rec4["histogram"]["identical"])
        std = standard("1 2 3 4 5", "--tests", "freq", "--compare-spins", "1 2 9 4 5")
        self.assertEqual(std["reconciliation"]["sequence_alignment"]["levenshtein_distance"], 1)

    def test_v3_generators_canonical_and_signatures(self):
        import generators as gen
        for profile in ("eu", "us", "fr"):
            valid = set(a.pockets(profile))
            for name in gen.SPECS:
                seq = gen.generate(name, 80, seed=42, profile=profile)
                self.assertEqual(len(seq), 80)
                self.assertTrue(set(seq).issubset(valid))
        self.assertEqual(gen.generate("sha256_ctr", 100, seed=7),
                         gen.generate("sha256_ctr", 100, seed=7))
        self.assertNotEqual(gen.generate("sha256_ctr", 100, seed=7),
                            gen.generate("sha256_ctr", 100, seed=8))

        fair = gen.evaluate_generator("sha256_ctr", n=1000, draws=299, seed=20261218)
        self.assertEqual(fair["freq_signals"], [])
        self.assertEqual(fair["order_signals"], [])
        self.assertIsNone(fair["eprocess_alarm"])
        self.assertLess(fair["changepoint_log_bf10"], 3.0)

        mod = gen.evaluate_generator("iid_modulo_bias_6bit", n=1200, draws=299, seed=20261218)
        self.assertIn("freq", mod["freq_signals"])
        self.assertEqual(mod["order_signals"], [])
        self.assertLess(mod["changepoint_log_bf10"], 3.0)

        lcg = gen.evaluate_generator("defective_lcg_mod256", n=1000, draws=299, seed=20261218)
        self.assertIn("lags", lcg["order_signals"])
        self.assertIn("mi", lcg["order_signals"])

        sec = gen.evaluate_generator("physical_sector_bias", n=1200, draws=299, seed=20261218)
        self.assertIn("sector", sec["freq_signals"])
        self.assertIn("harmonic1", sec["freq_signals"])
        self.assertIsNotNone(sec["eprocess_alarm"])
        self.assertLess(sec["changepoint_log_bf10"], 0.0)

        quad = gen.evaluate_generator("quad_harmonic_wheel", n=1200, draws=299, seed=20261218)
        self.assertIn("harmonics", quad["freq_signals"])
        self.assertEqual(quad["circular_selected_order"], 4)
        self.assertTrue(quad["circular_beats_uniform"])

        shift = gen.evaluate_generator("late_regime_shift", n=1200, draws=299, seed=20261218)
        self.assertGreater(shift["changepoint_log_bf10"], 5.0)
        self.assertLessEqual(abs(shift["changepoint_map_split"] - 720), 60)
        self.assertIsNotNone(shift["edetector_alarm"])
        self.assertGreater(shift["edetector_alarm"], 720)

        lag2 = gen.evaluate_generator("lag2_periodic_coupler", n=1200, draws=299, seed=20261218)
        self.assertIn("lags", lag2["order_signals"])
        self.assertNotIn("repeat", lag2["order_signals"])
        self.assertNotIn("shift", lag2["order_signals"])


def calibrate(trials=200, draws=599, seed=731509):
    """Independent smoke check, not a power guarantee. Count adjusted rejections and resolved signals."""
    a.load_stats()
    np = a.np
    labels = a.pockets("eu")
    red = np.array([i for i, v in enumerate(labels) if v in a.RED])
    rest = np.array([i for i, v in enumerate(labels) if v not in a.RED])
    cfg = a.options(["--profile", "eu", "--mode", "standard", "--spins", "1", "--draws", str(draws), "--tests", "freq,sector,repeat,shift"])
    print(json.dumps({"seed": seed, "trials_per_case": trials, "draws": draws,
                      "columns": ["freq", "sector", "repeat", "shift", "any", "any_stable"]}), flush=True)
    for j, case in enumerate(("uniform", "p04", "copy02", "red_shift", "p06", "short_uniform", "short_p06", "arc_5")):
        rng = np.random.default_rng([seed, j])
        n = 80 if case.startswith("short") else 1000
        cfg.point_p = .06 if case.endswith("p06") else .04
        counts = np.zeros(6, dtype=int)
        for trial in range(trials):
            if case == "arc_5":
                q = a.d.alternative(37, 5, .04)
                x = rng.choice([labels.index(t) for t in a.d.EU], size=n, p=q)
            elif case == "red_shift":
                prob = 18/37 + np.repeat([.06, -.06], n//2)
                x = np.where(rng.random(n) < prob, rng.choice(red, n), rng.choice(rest, n))
            elif case.endswith(("p04", "p06")):
                q = cfg.point_p
                x = rng.choice(37, size=n, p=[q] + [(1-q)/36]*36)
            else:
                x = rng.integers(37, size=n)
                if case == "copy02":
                    for pos in np.flatnonzero(rng.random(n-1) < .02) + 1:
                        x[pos] = x[pos-1]
            cfg.seed = seed + 1 + j * trials + trial
            group = {"values": [labels[i] for i in x], "metadata": {}, "order": "as_supplied"}
            results = a.audit([group], "eu", cfg)["segments"][0]["tests"]
            reject = [r["reject_adjusted"] for r in results]
            counts += reject + [any(reject), any(r["decision"] == "signal" for r in results)]
        print(json.dumps({case: counts.tolist()}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--calibrate"]:
        calibrate()
    else:
        unittest.main()
