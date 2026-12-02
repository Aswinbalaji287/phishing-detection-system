"""Compare the re-implemented URL features with the values stored in the dataset (per-feature agreement).
    python scripts/validate_extractor.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.url_features import URL_FEATURES, load_brands, load_random_model, url_features  # noqa: E402

load_brands(ROOT / "data" / "brands.txt")
load_random_model(ROOT / "models" / "random_domain_model.joblib")
d = pd.read_csv(ROOT / "data" / "raw" / "dataset_phishing.csv")
calc = pd.DataFrame([url_features(u) for u in d.url])
rows = []
for c in URL_FEATURES:
    a, b = calc[c].to_numpy(float), d[c].to_numpy(float)
    rows.append({"feature": c, "agreement": float(np.mean(np.isclose(a, b, atol=1e-6)))})
res = pd.DataFrame(rows).sort_values("agreement")
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nmean agreement {res.agreement.mean():.4f} | exact on {int((res.agreement > .999).sum())} of {len(res)} features")
(ROOT / "results").mkdir(exist_ok=True)
res.to_csv(ROOT / "results" / "extractor_validation.csv", index=False)
json.dump({"mean_agreement": float(res.agreement.mean()), "features": len(res),
           "exact_features": int((res.agreement > .999).sum()),
           "per_feature": dict(zip(res.feature, res.agreement))}, open(ROOT / "results" / "extractor_validation.json", "w"), indent=2)
