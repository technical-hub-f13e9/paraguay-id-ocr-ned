"""Evaluate the three OCR models on four base and two combined datasets."""
import argparse
from pathlib import Path
import tempfile
import pandas as pd
from ocr_ned_evaluation import evaluate, load_csv, ema_summary, export_reports
from consolidate_benchmarks import collect_benchmarks

MODELS = {"deepseek": "DeepSeek-OCR", "paddleocr": "PaddleOCR-VL", "mineru": "MinerU2.5"}
DATASETS = {"original": "Real original", "aumentada": "Real augmented",
            "sintetico": "Synthetic original", "sintetico_aum": "Synthetic augmented"}


def run(root, output=None):
    root = Path(root)
    output = Path(output) if output is not None else root
    summaries, details, audits = [], [], []
    for model, label in MODELS.items():
        base_details = {}
        for folder, dataset in DATASETS.items():
            gt = load_csv(root / folder / "gt.csv")
            # This dataset includes its originals in the same ground truth CSV.
            if folder == "sintetico_aum":
                gt = gt.loc[gt["source_type"] == "synthetic_augmented"].copy()
            pred_path = root / folder / "resultado" / model / "resultado_dep.csv"
            pred = load_csv(pred_path)
            missing = set(gt["archivo"]) - set(pred["archivo"])
            extra = set(pred["archivo"]) - set(gt["archivo"])
            if missing or extra:
                raise ValueError(f"{dataset}/{label}: unmatched files: missing={len(missing)}, extra={len(extra)}")
            with tempfile.TemporaryDirectory() as tmp:
                gt_path = Path(tmp) / "gt.csv"
                gt.to_csv(gt_path, index=False)
                detail, _, ema = evaluate(gt_path, pred_path, output / folder / "resultado" / model / "metricas_ned.xlsx")
            detail.insert(0, "dataset", dataset)
            detail.insert(0, "model", label)
            base_details[folder] = detail
            details.append(detail)
            ema.insert(0, "dataset", dataset)
            ema.insert(0, "model", label)
            summaries.append(ema)
            audits.append({"model": label, "dataset": dataset, "ground_truth": len(gt), "predictions": len(pred), "matched": len(detail), "missing": len(missing), "extra": len(extra)})
        for folders, dataset in [(("original", "aumentada"), "Real combined"),
                                 (("sintetico", "sintetico_aum"), "Synthetic combined")]:
            combined = pd.concat([base_details[f] for f in folders], ignore_index=True)
            if combined["archivo"].duplicated().any():
                raise ValueError(f"{label}/{dataset}: duplicate original/augmented image")
            combined["dataset"] = dataset
            ema = ema_summary(combined)
            ema.insert(0, "dataset", dataset)
            ema.insert(0, "model", label)
            ned = pd.DataFrame({"metric": ["ned_text", "ned_dates", "ned_id", "ned_overall"]})
            ned["mean"] = [combined[m].mean() for m in ned["metric"]]
            combined_folder = "real_combinado" if dataset == "Real combined" else "sintetico_combinado"
            export_reports(output / combined_folder / "resultado" / model / "metricas_ned.xlsx",
                           {"detalle": combined, "resumen": ned, "ema": ema})
            summaries.append(ema)
    export_reports(output / "comparacion_ema.xlsx", {"ema": pd.concat(summaries, ignore_index=True),
                   "detalle": pd.concat(details, ignore_index=True), "cobertura": pd.DataFrame(audits), **collect_benchmarks(root)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--experiments", type=Path, default=Path(__file__).resolve().parent.parent / "experimento")
    cli.add_argument("--output", type=Path, help="Raiz de salida; por defecto la carpeta indicada por --experiments")
    args = cli.parse_args()
    run(args.experiments, args.output)


if __name__ == "__main__":
    main()
