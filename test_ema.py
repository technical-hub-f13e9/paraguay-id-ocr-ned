import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import ocr_ned_evaluation as ev


class EMATests(unittest.TestCase):
    def detail(self, values):
        return pd.DataFrame([{f: v for f in ev.FIELDS} for v in values])

    def test_perfect(self):
        self.assertTrue((ev.ema_summary(self.detail([0, 0]))["EMA"] == 100).all())

    def test_no_matches(self):
        self.assertTrue((ev.ema_summary(self.detail([1, .2]))["EMA"] == 0).all())

    def test_invalid(self):
        for invalid in [None, float("nan"), float("inf"), -1, 1.1, "0", True]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ev.ema_summary(self.detail([invalid]))
        with self.assertRaises(ValueError):
            ev.ema_summary(pd.DataFrame())

    def test_string_equivalence(self):
        for gt, pred in [("ANA", "ana"), (" A  B ", "a b"), ("", ""), ("ABC", ""), ("001", "01"), ("A", "B")]:
            a, b = ev.normalize(gt), ev.normalize(pred)
            self.assertEqual(int(a == b), ev.exact_from_ned(ev.normalized_edit_distance(a, b)))

    def test_groups_and_bounds(self):
        row = dict.fromkeys(ev.FIELDS, 0)
        row["nombres"] = 1
        detail = ev.add_ema(pd.DataFrame([row]))
        self.assertEqual(detail.EMA_text[0], 75)
        self.assertAlmostEqual(detail.EMA_overall[0], 600/7)
        summary = ev.ema_summary(detail).set_index("metric")
        self.assertEqual(summary.loc["EMA_overall", "correct"], 6)
        self.assertEqual(summary.loc["EMA_overall", "incorrect"], 1)
        self.assertEqual(summary.loc["EMA_overall", "evaluated"], 7)
        self.assertTrue(summary.EMA.between(0, 100).all())
        self.assertAlmostEqual(summary.loc["EMA_overall", "EMA"], summary.loc[["EMA_"+f for f in ev.FIELDS], "EMA"].mean())

    def test_combined_weighting(self):
        a, b = self.detail([0]), self.detail([1, 1, 1])
        combined = ev.ema_summary(pd.concat([a, b]))
        self.assertTrue((combined.EMA == 25).all())
        self.assertNotEqual(combined.EMA[0], 50)

    def test_integration_ned_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gt = pd.DataFrame([{ "archivo": "a.png", **dict.fromkeys(ev.FIELDS, "ABC")}])
            pred = gt.copy(); pred["nombres"] = "AB"; pred["sexo"] = ""
            gt.to_csv(root/"gt.csv", index=False); pred.to_csv(root/"pred.csv", index=False)
            detail, summary, ema = ev.evaluate(root/"gt.csv", root/"pred.csv", root/"out.xlsx")
            self.assertAlmostEqual(detail.nombres[0], 1/3)
            self.assertEqual(detail.sexo[0], 1)
            self.assertAlmostEqual(detail.ned_overall[0], (1/3+1)/7)
            self.assertAlmostEqual(detail.ned_text[0], (1/3+1)/4)
            self.assertTrue((detail[["EMA_nombres", "EMA_sexo"]] == 0).all().all())
            with pd.ExcelFile(root/"out.xlsx") as workbook:
                self.assertEqual(set(workbook.sheet_names), {"detalle", "resumen", "ema"})
            self.assertTrue((root/"out_ema.csv").exists())
            with patch.object(ev, "normalized_edit_distance", return_value=float("nan")):
                with self.assertRaises(ValueError):
                    ev.evaluate(root/"gt.csv", root/"pred.csv", root/"bad.xlsx")


if __name__ == "__main__":
    unittest.main()
