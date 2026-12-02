"""
MODULE 3 - Feature Selection
============================
Three-stage filter + embedded selection:
  Stage 1  Variance / support filter : drop constant features and features that are non-zero in fewer than
                                       `min_nonzero` training rows.
  Stage 2  Consensus ranking         : average rank of three complementary scores
                                       - Chi-square (on min-max scaled features)
                                       - Mutual information
                                       - Random-Forest impurity importance
  Stage 3  k selection               : cross-validated accuracy of the top-k subsets; the SMALLEST k within
                                       `tolerance` of the best accuracy is kept (parsimony rule).
All statistics use training data only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler

from .config import CONFIG


@dataclass
class SelectionResult:
    selected: list[str]
    ranking: pd.DataFrame
    k_curve: pd.DataFrame
    n_raw: int
    n_after_filter: int
    details: dict = field(default_factory=dict)


class HybridFeatureSelector:
    def __init__(self, min_nonzero=None, candidate_k=None, tolerance=None, cv_folds=None, random_state=None):
        fs = CONFIG["feature_selection"]
        self.min_nonzero = fs["min_nonzero"] if min_nonzero is None else min_nonzero
        self.candidate_k = candidate_k or fs["candidate_k"]
        self.tolerance = fs["tolerance"] if tolerance is None else tolerance
        self.cv_folds = cv_folds or fs["cv_folds"]
        self.random_state = CONFIG["project"]["random_state"] if random_state is None else random_state
        self.result: SelectionResult | None = None

    def support_filter(self, X: pd.DataFrame) -> list[str]:
        nz = (X != 0).sum(axis=0)
        return [c for c in X.columns if nz[c] >= self.min_nonzero and X[c].nunique() > 1]

    def rank(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        Xs = MinMaxScaler().fit_transform(X)
        ch, _ = chi2(Xs, y)
        mi = mutual_info_classif(X, y, random_state=self.random_state)
        rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=self.random_state).fit(X, y)
        df = pd.DataFrame({"feature": X.columns, "chi2": np.nan_to_num(ch), "mutual_info": mi,
                           "rf_importance": rf.feature_importances_,
                           "mean_phishing": X[y == 1].mean().to_numpy(), "mean_legitimate": X[y == 0].mean().to_numpy()})
        for m in ("chi2", "mutual_info", "rf_importance"):
            df[f"rank_{m}"] = df[m].rank(ascending=False, method="min")
        df["consensus_rank"] = df[["rank_chi2", "rank_mutual_info", "rank_rf_importance"]].mean(axis=1)
        return df.sort_values(["consensus_rank", "rf_importance"], ascending=[True, False]).reset_index(drop=True)

    def choose_k(self, X: pd.DataFrame, y: pd.Series, ranking: pd.DataFrame) -> pd.DataFrame:
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        rows = []
        for k in sorted({min(k, len(ranking)) for k in self.candidate_k}):
            cols = ranking["feature"].iloc[:k].tolist()
            rf = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=self.random_state)
            acc = cross_val_score(rf, X[cols], y, cv=cv, scoring="accuracy")
            rows.append({"k": k, "cv_accuracy": acc.mean(), "cv_accuracy_std": acc.std()})
        return pd.DataFrame(rows)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HybridFeatureSelector":
        kept = self.support_filter(X)
        ranking = self.rank(X[kept], y)
        curve = self.choose_k(X[kept], y, ranking)
        best = curve["cv_accuracy"].max()
        k = int(curve.loc[curve["cv_accuracy"] >= best - self.tolerance, "k"].min())
        self.result = SelectionResult(selected=ranking["feature"].iloc[:k].tolist(), ranking=ranking, k_curve=curve,
                                      n_raw=X.shape[1], n_after_filter=len(kept),
                                      details={"best_k_accuracy": float(best), "chosen_k": k,
                                               "chosen_k_accuracy": float(curve.loc[curve.k == k, "cv_accuracy"].iloc[0]),
                                               "reduction_pct": round(100 * (1 - k / X.shape[1]), 2)})
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.result.selected]
