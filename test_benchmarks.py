import tempfile
import unittest
from pathlib import Path
import pandas as pd
from consolidate_benchmarks import METRICS, MODELS, DATASETS, select_benchmark, read_benchmark, summarize, collect_benchmarks


class BenchmarkTests(unittest.TestCase):
    def test_weighted_mean_and_peak(self):
        d = pd.DataFrame({"valid": [True]*4, "inference_time_s": [10, 2, 2, 2], "gpu_inference_peak_mb": [100, 20, 20, 20]})
        s = summarize(d, 4)
        self.assertEqual(s["inference_time_mean_s"], 4)
        self.assertEqual(s["gpu_peak_mean_mib"], 40)
        self.assertEqual(s["gpu_peak_max_mib"], 100)

    def test_read_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bench.xlsx"
            d=pd.DataFrame({"filename": ["a", "b", "c", "d"], **{m: [1.0, 1.0, 1.0, 1.0] for m in METRICS}, "error": ["", "HTTP 500", "", ""]})
            d.loc[2,"inference_time_s"] = float("inf")
            d.loc[3,"gpu_inference_peak_mb"] = -1
            d.to_excel(p,sheet_name="Resultados",index=False)
            r=read_benchmark(p)
            self.assertEqual(r.valid.tolist(),[True,False,False,False])
            self.assertEqual(summarize(r,5)["missing_images"],1)
            d.loc[1,"filename"]="a"
            d.to_excel(p,sheet_name="Resultados",index=False)
            with self.assertRaises(ValueError): read_benchmark(p)

    def test_collection_missing_selection_and_no_double_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for model in MODELS:
                for i,folder in enumerate(DATASETS):
                    p=root/folder/"resultado"/model;p.mkdir(parents=True)
                    pd.DataFrame({"archivo":["a.png"]}).to_csv(p/"resultado_dep.csv",index=False)
                    if model=="paddleocr" and i==3: continue
                    d=pd.DataFrame({"filename":["a.png"], **{m:[i+1] for m in METRICS}})
                    d.to_excel(p/"ocr_benchmark_20260101_000000.xlsx",sheet_name="Resultados",index=False)
                    d["inference_time_s"]=i+2
                    d.to_excel(p/"ocr_benchmark_20260102_000000.xlsx",sheet_name="Resultados",index=False)
                    self.assertEqual(select_benchmark(p)[0].name,"ocr_benchmark_20260102_000000.xlsx")
            tables=collect_benchmarks(root)
            g=tables["rendimiento_general"].set_index("model")
            self.assertEqual(g.loc[MODELS["deepseek"],"valid_images"],4)
            self.assertEqual(g.loc[MODELS["deepseek"],"inference_time_mean_s"],3.5)
            self.assertEqual(g.loc[MODELS["paddleocr"],"missing_files"],1)
            self.assertEqual(g.loc[MODELS["paddleocr"],"coverage_pct"],75)
            self.assertEqual(len(tables["rendimiento_conjuntos"]),18)
            self.assertEqual(len(tables["benchmark_detalle"]),11)
            self.assertTrue(tables["rendimiento_general"].inference_time_mean_s.notna().all())


if __name__ == "__main__":
    unittest.main()
