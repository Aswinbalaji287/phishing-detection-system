"""
Integration layer - connects Modules 1-5 into one detection service (web app, CLI, REST API).

    typed URL -> M1 validate -> M2 URL + WHOIS/DNS features -> live model (or URL-only fallback) -> M5 SHAP
    dataset row (87 features) -> full model -> M5 SHAP
"""
from __future__ import annotations

import base64
import io
import time
from functools import cached_property

import joblib
import numpy as np
import pandas as pd

from .config import CONFIG, resolve
from .data_input import validate_url
from .ensemble import MODEL_LABELS
from .evaluation import local_explanation
from .explainability import ShapExplainer, narrative
from .url_features import extract_live, load_brands, load_random_model

MOD = resolve(CONFIG["paths"]["models_dir"])


def risk_band(p: float) -> str:
    return "High" if p >= 0.80 else "Medium" if p >= 0.50 else "Low" if p >= 0.25 else "Very low"


class _Model:
    def __init__(self, path):
        b = joblib.load(path)
        self.bundle, self.model, self.features, self.kind = b, b["model"], b["feature_names"], b["kind"]

    @cached_property
    def explainer(self):
        return ShapExplainer(self.model, self.bundle["background"], self.features)

    def members(self, x):
        m = self.model
        if not hasattr(m, "estimators_"):
            return {}
        return {MODEL_LABELS.get(n, n): float(e.predict_proba(x)[0, 1]) for (n, _), e in zip(m.estimators, m.estimators_)}


class PhishDetector:
    def __init__(self):
        for name in ("full_model.joblib", "live_model.joblib"):
            if not (MOD / name).exists():
                raise FileNotFoundError(f"{MOD / name} not found - run `python train.py` first.")
        load_brands(resolve("data/brands.txt"))
        load_random_model(MOD / "random_domain_model.joblib")
        self.full = _Model(MOD / "full_model.joblib")
        self.live = _Model(MOD / "live_model.joblib")
        self.url_only = _Model(MOD / "url_only_model.joblib") if (MOD / "url_only_model.joblib").exists() else None

    def _predict(self, m: _Model, feats: dict, explain: bool, title: str) -> dict:
        X = pd.DataFrame([[feats.get(c, 0) for c in m.features]], columns=m.features).astype(float)
        t0 = time.perf_counter()
        p = float(m.model.predict_proba(X.to_numpy())[0, 1])
        out = {"probability": p, "label": "PHISHING" if p >= .5 else "LEGITIMATE", "risk": risk_band(p),
               "members": m.members(X.to_numpy()), "predict_ms": (time.perf_counter() - t0) * 1000,
               "model_kind": m.kind, "n_features": len(m.features)}
        if explain:
            t1 = time.perf_counter()
            ex = m.explainer.explain_one(X)
            out.update({"explanation": ex, "narrative": narrative(ex, out["label"]), "explain_ms": (time.perf_counter() - t1) * 1000})
            buf = io.BytesIO()
            local_explanation(ex, buf, title.format(label=out["label"]))
            out["chart_png"] = base64.b64encode(buf.getvalue()).decode()
        return out

    def analyse_url(self, raw_url: str, online: bool | None = None, explain: bool = True) -> dict:
        url = validate_url(raw_url)
        online = CONFIG["live"]["online_lookups"] if online is None else online
        t0 = time.perf_counter()
        feats, info = extract_live(url, online=online)
        info["extract_ms"] = (time.perf_counter() - t0) * 1000
        lookups_ok = online and not (str(info.get("whois", "")).startswith("lookup failed") and str(info.get("dns", "")).startswith("no NS"))
        use = self.live if (lookups_ok or self.url_only is None) else self.url_only
        r = self._predict(use, feats, explain, "Why {label}? - top feature contributions (SHAP)")
        r.update({"url": url, "source": "typed URL", "host_info": info, "lookups_ok": bool(lookups_ok),
                  "model_note": ("Live model: URL + WHOIS/DNS features" if use is self.live else
                                 "URL-only fallback model: WHOIS/DNS lookups unavailable, host features not used"),
                  "features": {k: feats[k] for k in use.features}})
        return r

    def analyse_row(self, row: pd.Series, explain: bool = True, name: str = "dataset row") -> dict:
        feats = {c: float(row[c]) for c in self.full.features}
        r = self._predict(self.full, feats, explain, "Why {label}? - full-feature model (SHAP)")
        r.update({"url": str(row.get("url", name)), "source": "dataset row (87 features)", "features": feats,
                  "model_note": "Full model: all dataset features (URL + page content + external services)"})
        if "status" in row:
            r["actual"] = str(row["status"]).upper()
        return r

    def analyse_table(self, df: pd.DataFrame, online: bool = False) -> tuple[pd.DataFrame, str]:
        """Dataset-format CSV (feature columns) -> full model; URL-list CSV -> live / URL-only model."""
        if all(c in df.columns for c in self.full.features):
            X = df[self.full.features].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
            proba, mode = self.full.model.predict_proba(X)[:, 1], "full model (dataset features)"
        elif "url" in df.columns:
            proba = []
            for u in df["url"].astype(str):
                try:
                    proba.append(self.analyse_url(u, online=online, explain=False)["probability"])
                except ValueError:
                    proba.append(np.nan)
            proba = np.array(proba)
            mode = "live model (URLs extracted on the fly)" if online else "URL-only model (offline feature extraction)"
        else:
            raise ValueError("CSV needs either the dataset feature columns or a 'url' column.")
        res = pd.DataFrame({"url": df["url"].astype(str) if "url" in df.columns else [f"row_{i + 1}" for i in range(len(df))],
                            "probability": proba})
        res["prediction"] = np.where(res.probability.isna(), "INVALID", np.where(res.probability >= .5, "PHISHING", "LEGITIMATE"))
        res["risk"] = [risk_band(p) if p == p else "invalid URL" for p in res.probability]
        if "status" in df.columns:
            res["actual"] = df["status"].astype(str).str.upper().values
            res["correct"] = res.actual == res.prediction
        return res, mode
