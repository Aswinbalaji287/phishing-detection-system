"""Re-draw the result figures from saved results (no retraining needed):  python scripts/regenerate_figures.py
(ROC curves, SHAP beeswarm and the per-URL example need the models/raw SHAP values and are only drawn by train.py.)"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import evaluation as ev  # noqa: E402

R, F = ROOT / "results", ROOT / "results" / "figures"
F.mkdir(parents=True, exist_ok=True)
m = json.load(open(R / "metrics.json"))
ev.dataset_overview(m["dataset"], F / "01_dataset_overview.png")
for kind, p in (("full", ""), ("live", "live_")):
    k = m[kind]
    models = pd.read_csv(R / f"{kind}_model_comparison.csv")
    best = models[models.selected].iloc[0].to_dict()
    ev.k_curve(pd.read_csv(R / f"{kind}_feature_selection_curve.csv"), k["feature_selection"]["n_selected"],
               F / f"{p}03_feature_selection_curve.png", f"Feature-selection curve ({kind} model)")
    ev.top_features(pd.read_csv(R / f"{kind}_feature_ranking.csv"), 20, F / f"{p}04_top_features.png")
    ev.cv_comparison(models, F / f"{p}05_cv_model_comparison.png")
    ev.confusion(best, best["label"], F / f"{p}06_confusion_matrix.png")
    ev.nested_folds(k["nested_cv"], F / f"{p}08_nested_cv_folds.png", f"Nested group-aware CV per fold ({kind} model)")
    ev.shap_global_bar(pd.read_csv(R / f"{kind}_shap_global_importance.csv", index_col=0).iloc[:, 0], F / f"{p}09_shap_global_importance.png")
ev.full_vs_live(m["full"]["nested_cv"], m["live"]["nested_cv"], F / "11_full_vs_live.png")
if "ablation" in m:
    ev.group_ablation(m["ablation"], F / "12_feature_group_ablation.png")
print("figures regenerated in", F)
