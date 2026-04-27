import pandas as pd
from rapidfuzz.distance import Levenshtein

# =====================================================
# NORMALIZATION
# =====================================================

def normalize(text):
    if pd.isna(text):
        return ""
    return " ".join(str(text).split()).strip()


# =====================================================
# NORMALIZED EDIT DISTANCE
# =====================================================

def normalized_edit_distance(s1, s2):
    if not s1 and not s2:
        return 0.0
    distance = Levenshtein.distance(s1, s2)
    print(f"Comparing: '{s1}' vs '{s2}' -> distance: {distance}")
    return distance / max(len(s1), len(s2))


# =====================================================
# DATA LOADING
# =====================================================

df_gt = pd.read_csv("ground_truth.csv", sep=";")
df_pred = pd.read_csv("results.csv", sep=";")

df = pd.merge(df_gt, df_pred, on="archivo", suffixes=("_gt", "_pred"))

results = []

# =====================================================
# PROCESSING
# =====================================================

for _, row in df.iterrows():

    fields = {
        "apellidos": ("apellidos_gt", "apellidos_pred", "text"),
        "nombres": ("nombres_gt", "nombres_pred", "text"),
        "lugar_nacimiento": ("lugar_nacimiento_gt", "lugar_nacimiento_pred", "text"),
        "sexo": ("sexo_gt", "sexo_pred", "text"),
        "fecha_nacimiento": ("fecha_nacimiento_gt", "fecha_nacimiento_pred", "date"),
        "fecha_vencimiento": ("fecha_vencimiento_gt", "fecha_vencimiento_pred", "date"),
        "numero_documento": ("numero_documento_gt", "numero_documento_pred", "id")
    }

    ned_by_field = {}
    text_vals, date_vals, id_vals = [], [], []

    for field_name, (gt_col, pred_col, field_type) in fields.items():

        s1 = normalize(row[gt_col])
        s2 = normalize(row[pred_col])

        ned = normalized_edit_distance(s1, s2)
        ned_by_field[field_name] = ned

        if field_type == "text":
            text_vals.append(ned)
        elif field_type == "date":
            date_vals.append(ned)
        else:
            id_vals.append(ned)

    # =====================================================
    # AVERAGES
    # =====================================================

    ned_text = sum(text_vals) / len(text_vals) if text_vals else 0
    ned_dates = sum(date_vals) / len(date_vals) if date_vals else 0
    ned_id = sum(id_vals) / len(id_vals) if id_vals else 0

    # OVERALL
    all_vals = text_vals + date_vals + id_vals
    ned_overall = sum(all_vals) / len(all_vals) if all_vals else 0

    results.append({
        "archivo": row["archivo"],
        "ned_text": ned_text,
        "ned_dates": ned_dates,
        "ned_id": ned_id,
        "ned_overall": ned_overall,
        **ned_by_field
    })


# =====================================================
# RESULTS
# =====================================================

df_results = pd.DataFrame(results)

df_summary = pd.DataFrame({
    "metric": ["ned_text", "ned_dates", "ned_id", "ned_overall"],
    "mean": [
        df_results["ned_text"].mean(),
        df_results["ned_dates"].mean(),
        df_results["ned_id"].mean(),
        df_results["ned_overall"].mean()
    ]
})


# =====================================================
# EXPORT
# =====================================================

output_file = "metricas_ned.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    df_results.to_excel(writer, sheet_name="detalle", index=False)
    df_summary.to_excel(writer, sheet_name="resumen", index=False)

print(f"File generated: {output_file}")