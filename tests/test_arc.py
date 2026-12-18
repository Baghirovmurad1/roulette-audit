import sys
from pathlib import Path
import io
import unittest
from contextlib import redirect_stderr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze as a
import diagnostics


def standard(spins, *args):
    return a.run(a.options(["--mode", "standard", "--profile", "eu", "--draws", "199",
                            "--spins", spins, *args]))


class Arc(unittest.TestCase):
    def test_row_shape(self):
        t, = standard(" ".join(str(i) for i in range(37)), "--tests", "arc",
                      "--arc-start", "15", "--width", "5")["segments"][0]["tests"]
        self.assertEqual(t["test"], "arc")
        self.assertIs(t["exploratory_arc"], False)
        self.assertEqual(t["arc_start"], "15")
        self.assertEqual(len(t["arc_pockets"]), 5)

    def test_pockets_follow_the_rim(self):
        t, = standard(" ".join(str(i) for i in range(37)), "--tests", "arc",
                      "--arc-start", "15", "--width", "5")["segments"][0]["tests"]
        ring = diagnostics.rim(37)
        start = ring.index("15")
        self.assertEqual(t["arc_pockets"], list(ring[start:start + 5]))

    def test_arc_start_implies_the_test(self):
        self.assertIn("arc", a.options(["--mode", "standard", "--profile", "eu",
                                        "--spins", "1 2 3", "--arc-start", "7"]).tests)

    def test_unknown_pocket_rejected(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            a.options(["--mode", "standard", "--profile", "eu", "--spins", "1",
                       "--arc-start", "99"])

    def test_width_bounds(self):
        for w in ("1", "38"):
            with self.subTest(width=w), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                a.options(["--mode", "standard", "--profile", "eu", "--spins", "1",
                           "--arc-start", "7", "--width", w])


if __name__ == "__main__":
    unittest.main()

