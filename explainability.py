"""
MODULE 5 - SHAP Explainability
==============================
SHAP (SHapley Additive exPlanations) attributes a prediction to the input features using Shapley
values from cooperative game theory:

    f(x) = E[f(X)]  +  sum_i  phi_i(x)

    E[f(X)]  : base value - average phishing probability over a background sample of training URLs
    phi_i(x) : contribution of feature i (positive -> pushes towards PHISHING, negative -> LEGITIMATE)

Because the final model is an *ensemble* (voting / stacking of six heterogeneous learners) a
model-agnostic Permutation explainer is applied to the ensemble's probability output, so the
explanation describes the actual deployed model and not a surrogate.

Outputs
  * local explanation  - per-URL ranked feature contributions (used by the web UI)
  * global explanation - mean |SHAP| ranking + beeswarm plot over many test URLs
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from .config import CONFIG
from .feature_info import describe, short_name


class ShapExplainer:
    def __init__(self, model, X_background: pd.DataFrame, feature_names: list[str], n_background=None, seed=None):
        cfg = CONFIG["explainability"]
        seed = CONFIG["project"]["random_state"] if seed is None else seed
        n_background = n_background or cfg["background_samples"]
        self.model = model
        self.feature_names = list(feature_names)
        bg = shap.sample(X_background[self.feature_names].to_numpy(dtype=float),
                         min(n_background, len(X_background)), random_state=seed)
        self.background = bg
        self._masker = shap.maskers.Independent(bg, max_samples=len(bg))
        self._explainer = shap.PermutationExplainer(self._f, self._masker, feature_names=self.feature_names,
                                                    seed=seed)

    def _f(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]

    def shap_values(self, X: pd.DataFrame) -> shap.Explanation:
        X = X[self.feature_names].to_numpy(dtype=float)
        return self._explainer(X, max_evals=2 * len(self.feature_names) + 1, silent=True)

    def explain_one(self, x: pd.DataFrame, top_n: int | None = None) -> dict:
        """Return a JSON-serialisable explanation for a single URL."""
        top_n = top_n or CONFIG["explainability"]["top_features_display"]
        ex = self.shap_values(x)
        vals, base = ex.values[0], float(np.atleast_1d(ex.base_values)[0])
        xs = x[self.feature_names].to_numpy()[0]
        order = np.argsort(-np.abs(vals))
        contribs = []
        for i in order:
            name = self.feature_names[i]
            group, desc = describe(name)
            contribs.append({"feature": name, "short": short_name(name), "value": float(xs[i]), "present": bool(xs[i]),
                             "shap": float(vals[i]), "group": group, "description": desc})
        return {"base_value": base, "prediction": base + float(vals.sum()), "contributions": contribs,
                "top": contribs[:top_n],
                "towards_phishing": [c for c in contribs if c["shap"] > 0.005][:top_n],
                "towards_legitimate": [c for c in contribs if c["shap"] < -0.005][:top_n]}


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def narrative(expl: dict, label: str) -> str:
    """Plain-English explanation sentence for the UI / reports."""
    up = [f"{c['short']} = {_fmt(c['value'])}" for c in expl["towards_phishing"][:3]]
    down = [f"{c['short']} = {_fmt(c['value'])}" for c in expl["towards_legitimate"][:3]]
    parts = []
    if up:
        parts.append("pushed towards PHISHING by " + ", ".join(up))
    if down:
        parts.append("pulled towards LEGITIMATE by " + ", ".join(down))
    return f"Classified as {label}: the score was " + ("; ".join(parts) if parts else "not dominated by any single feature") + "."
