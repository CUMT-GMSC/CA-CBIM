"""Smoke tests with an optional full-size Web-EPA numerical regression."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent
WEB = ROOT/"datasets/web-EPA_4271_8965D.txt"

class IndependentRun(unittest.TestCase):
    def run_case(self,*options):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,"-E","-B",str(ROOT/"main.py"),"--output",tmp,
                            *options],cwd=tmp,check=True)
            with (Path(tmp)/"scores.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            for row in rows:
                budget = float(row["budget"])
                with np.load(Path(tmp)/f"{row['method']}_B{budget:g}.npz") as z:
                    c = z["c"]
                    self.assertEqual(len(c),len(z["node_ids"]))
                    self.assertTrue(np.all((c>=-1e-9)&(c<=z["cap"]+1e-9)))
                    self.assertLessEqual(c.sum(),budget+1e-9)
                    self.assertAlmostEqual(c.sum(),float(row["sum_c"]))
                for key in ("train_F","eval_F"):
                    self.assertTrue(0 <= float(row[key]) <= 1)
            return rows

    def test_methods(self):
        methods = "CA-CBIM UC UC+CD GD-CDB Greedy PGA multi no-kkt no-pair no-bundle no-lookahead no-secant no-pair-secant".split()
        rows = self.run_case("--methods",*methods,"--train","400","--eval","400")
        self.assertEqual([r["method"] for r in rows],methods)

    def test_response_families(self):
        for family,shape in [("cim","concave"),("tcss","convex"),("wide","mixed")]:
            self.run_case("--setting",family,"--regime",shape,"--cost","degree",
                          "--train","300","--eval","500","--budgets","10","30")

    @unittest.skipUnless(WEB.exists(),"Web-EPA data not installed")
    def test_web_epa(self):
        row, = self.run_case("--graph",str(WEB),"--train","100000","--eval","100000")
        self.assertAlmostEqual(float(row["train_F"]),.25660127246021,delta=1e-12)
        self.assertAlmostEqual(float(row["eval_F"]),.2571026350068734,delta=1e-12)

if __name__ == "__main__":
    unittest.main()
