"""Consolidate existing OCR benchmarks; never executes inference."""
import argparse
from pathlib import Path
import csv
import math
import re
import pandas as pd
from ocr_ned_evaluation import export_reports

MODELS = {"deepseek": "DeepSeek-OCR", "paddleocr": "PaddleOCR-VL", "mineru": "MinerU2.5"}
DATASETS = {"original": "Real original", "aumentada": "Real augmented",
            "sintetico": "Synthetic original", "sintetico_aum": "Synthetic augmented"}
METRICS = ["load_time_s", "gpu_load_peak_mb", "inference_time_s", "gpu_inference_peak_mb"]


def select_benchmark(folder):
    candidates = [p for p in folder.glob("ocr_benchmark_*.xlsx")
                  if re.fullmatch(r"ocr_benchmark_\d{8}_\d{6}\.xlsx", p.name)]
    # Timestamp in the filename, not filesystem modification time.
    if candidates:
        return max(candidates, key=lambda p: p.name), len(candidates)
    legacy = [folder / name for name in ("ocr_benchmark.xlsx", "benchmark.xlsx") if (folder / name).is_file()]
    if len(legacy) > 1:
        raise ValueError(f"Ambiguous legacy benchmarks in {folder}")
    return (legacy[0], 1) if legacy else (None, 0)


def read_benchmark(path):
    frame = pd.read_excel(path, sheet_name="Resultados", dtype={"filename": str, "archivo": str})
    if "filename" not in frame and "archivo" in frame:
        frame = frame.rename(columns={"archivo": "filename"})
    missing = set(["filename", *METRICS]) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    frame["filename"] = frame["filename"].fillna("").astype(str).str.strip()
    if frame.filename.eq("").any() or frame.filename.duplicated().any():
        raise ValueError(f"{path}: blank or duplicate filenames")
    if "error" not in frame:
        frame["error"] = ""
    frame["error"] = frame.error.fillna("").astype(str).str.strip()
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    numeric_ok = frame[METRICS].map(lambda v: pd.notna(v) and math.isfinite(v) and v >= 0).all(axis=1)
    frame["valid"] = numeric_ok & frame.error.eq("")
    frame.loc[~numeric_ok & frame.error.eq(""), "error"] = "Missing, non-finite or negative benchmark metric"
    return frame


def summarize(frame, expected, missing_files=0, invalid_files=0):
    valid = frame.loc[frame.valid] if not frame.empty else frame
    n = len(valid)
    return {"expected_images": expected, "recorded_images": len(frame), "valid_images": n,
            "invalid_images": len(frame) - n, "missing_images": max(expected - len(frame), 0),
            "missing_files": missing_files, "invalid_files": invalid_files,
            "coverage_pct": 100 * n / expected if expected else float("nan"),
            "inference_time_mean_s": valid.inference_time_s.mean() if n else float("nan"),
            "inference_time_total_s": valid.inference_time_s.sum() if n else float("nan"),
            "gpu_peak_mean_mib": valid.gpu_inference_peak_mb.mean() if n else float("nan"),
            "gpu_peak_max_mib": valid.gpu_inference_peak_mb.max() if n else float("nan")}


def collect_benchmarks(root):
    root = Path(root)
    records, sources, summaries, general = [], [], [], []
    empty = pd.DataFrame(columns=["model", "dataset", "filename", *METRICS, "error", "valid", "source"])
    for model, label in MODELS.items():
        frames, expected_by_set, problems = {}, {}, {}
        for folder, dataset in DATASETS.items():
            location = root / folder / "resultado" / model
            # Ground truth prevents partial OCR output from inflating reported coverage.
            population = next((p for p in (root / folder / "gt.csv", location / "resultado_dep.csv", location / "resultados.csv") if p.is_file()), None)
            if population is None:
                raise FileNotFoundError(f"No image population CSV in {location}")
            with population.open(encoding="utf-8-sig") as stream:
                header = stream.readline()
            try:
                separator = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
            except csv.Error:
                separator = ","
            pred = pd.read_csv(population, sep=separator, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            if population.name == "gt.csv" and folder == "sintetico_aum" and "source_type" in pred:
                pred = pred.loc[pred.source_type == "synthetic_augmented"]
            key = "archivo" if "archivo" in pred else "filename"
            if key not in pred:
                raise ValueError(f"{population}: missing archivo/filename")
            expected_names = pred[key].str.strip()
            if expected_names.eq("").any() or expected_names.duplicated().any():
                raise ValueError(f"{population}: duplicate/blank image identifiers")
            expected = len(pred)
            expected_by_set[folder] = expected
            source, candidates = select_benchmark(location)
            frame, status, message, extra, invalid_file = empty.copy(), "missing", "Benchmark not found", 0, 0
            if source:
                try:
                    loaded = read_benchmark(source)
                    extra = int((~loaded.filename.isin(expected_names)).sum())
                    frame = loaded.loc[loaded.filename.isin(expected_names)].copy()
                    frame.insert(0, "dataset", dataset)
                    frame.insert(0, "model", label)
                    frame["source"] = str(source.resolve())
                    status, message = "ok", ""
                    if extra or len(frame) != expected or not frame.valid.all():
                        status, message = "partial", "See missing/extra/invalid image counts"
                except (ValueError, OSError, KeyError) as error:
                    status, message, invalid_file = "invalid", str(error), 1
            missing_file = int(source is None)
            problems[folder] = (missing_file, invalid_file)
            frames[folder] = frame
            records.append(frame)
            sources.append({"model": label, "dataset": dataset, "source": str(source.resolve()) if source else "",
                            "candidate_files": candidates, "population_source": str(population.resolve()), "status": status, "message": message,
                            "extra_images": extra, **summarize(frame, expected, missing_file, invalid_file)})
            summaries.append({"model": label, "dataset": dataset, **summarize(frame, expected, missing_file, invalid_file)})
        for folders, dataset in [(("original", "aumentada"), "Real combined"),
                                 (("sintetico", "sintetico_aum"), "Synthetic combined")]:
            combined = pd.concat([frames[f] for f in folders], ignore_index=True)
            summaries.append({"model": label, "dataset": dataset,
                              **summarize(combined, sum(expected_by_set[f] for f in folders),
                                          sum(problems[f][0] for f in folders), sum(problems[f][1] for f in folders))})
        # Only base datasets: never count combined rows twice.
        all_rows = pd.concat(list(frames.values()), ignore_index=True)
        general.append({"model": label, **summarize(all_rows, sum(expected_by_set.values()),
                       sum(p[0] for p in problems.values()), sum(p[1] for p in problems.values()))})
    return {"rendimiento_general": pd.DataFrame(general), "rendimiento_conjuntos": pd.DataFrame(summaries),
            "benchmark_detalle": pd.concat(records, ignore_index=True), "benchmark_fuentes": pd.DataFrame(sources)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--experiments", type=Path, default=Path(__file__).resolve().parent.parent / "experimento")
    cli.add_argument("--output", type=Path, help="Excel de salida; predeterminado: experimento/comparacion_rendimiento.xlsx")
    args = cli.parse_args()
    output = args.output or args.experiments / "comparacion_rendimiento.xlsx"
    tables = collect_benchmarks(args.experiments)
    export_reports(output, tables)
    print(tables["rendimiento_general"].to_string(index=False))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
