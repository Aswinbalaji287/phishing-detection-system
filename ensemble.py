"""
MODULE 4 - Ensemble Classification
==================================
Six diverse base learners
    Random Forest, Extra Trees, Histogram Gradient Boosting, CatBoost  (tree ensembles)
    Logistic Regression (linear, on standardised features), k-NN (instance-based, on standardised features)
are combined by a VOTING ensemble (Review-1 design):
    - soft voting : average of the predicted phishing probabilities  -> final model
    - hard voting : majority of the predicted labels                  -> compared
    - stacking    : logistic-regression meta-learner                  -> compared
Evaluation is group-aware: identical feature vectors never appear in both training and test folds.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

MODEL_LABELS = {
    "random_forest": "Random Forest", "extra_trees": "Extra Trees", "hist_gradient_boosting": "Hist. Gradient Boosting",
    "catboost": "CatBoost", "logistic_regression": "Logistic Regression", "knn": "k-NN",
    "soft_voting": "Soft-Voting Ensemble", "hard_voting": "Hard-Voting Ensemble", "stacking": "Stacking Ensemble",
}


def base_models(seed: int) -> dict:
    return {
        "random_forest": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed),
        "extra_trees": ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, random_state=seed),
        "catboost": CatBoostClassifier(iterations=800, depth=6, learning_rate=0.06, random_seed=seed, verbose=0,
                                       thread_count=2, allow_writing_files=False),
        "logistic_regression": make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                                                 random_state=seed),
                                             LogisticRegression(C=1.0, max_iter=3000)),
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
    }


def make_ensemble(strategy: str, names: list[str], seed: int, cv=None):
    """Voting / stacking ensemble over the given base learners."""
    b = base_models(seed)
    est = [(n, b[n]) for n in names]
    if strategy == "soft_voting":
        return VotingClassifier(est, voting="soft", n_jobs=1)
    if strategy == "hard_voting":
        return VotingClassifier(est, voting="hard", n_jobs=1)
    if strategy == "stacking":
        return StackingClassifier(est, final_estimator=LogisticRegression(max_iter=3000), cv=cv or 5, n_jobs=1)
    raise ValueError(strategy)


def metrics(y, pred, proba=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred), "f1": f1_score(y, pred), "mcc": matthews_corrcoef(y, pred),
           "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0,
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["roc_auc"] = roc_auc_score(y, proba) if proba is not None else float("nan")
    return out


def evaluate(model, X, y) -> dict:
    t0 = time.perf_counter()
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") and getattr(model, "voting", "soft") != "hard" else None
    ms = (time.perf_counter() - t0) / max(len(X), 1) * 1000
    return {**metrics(y, pred, proba), "inference_ms_per_url": ms, "model_kb": len(pickle.dumps(model)) / 1024}


def bootstrap_ci(model, X, y, n=1000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    pred = model.predict(X)
    accs, f1s = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        accs.append(accuracy_score(y[i], pred[i]))
        f1s.append(f1_score(y[i], pred[i]))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"accuracy_ci95": q(accs), "f1_ci95": q(f1s)}


def grouped_splits(y, groups, folds: int, seed: int):
    return list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def _base_fold(Xtr, ytr, gtr, Xte, names, seed, folds, with_oof=False):
    """Fit every base learner once -> test probabilities (+ grouped out-of-fold training probabilities)."""
    b = base_models(seed)
    proba = {n: clone(b[n]).fit(Xtr, ytr).predict_proba(Xte)[:, 1] for n in names}
    oof = None
    if with_oof:
        oof = np.zeros((len(ytr), len(names)))
        for tr, va in grouped_splits(ytr, gtr, folds, seed):
            for j, n in enumerate(names):
                oof[va, j] = clone(b[n]).fit(Xtr[tr], ytr[tr]).predict_proba(Xtr[va])[:, 1]
    return proba, oof


def _combine(proba, oof, ytr, names, members, strategies):
    """Ensemble predictions from stored base-learner outputs."""
    pred, prob = {}, {}
    for n in names:
        prob[n] = proba[n]; pred[n] = (proba[n] >= .5).astype(int)
    if "soft_voting" in strategies:
        prob["soft_voting"] = np.mean([proba[n] for n in members], axis=0)
        pred["soft_voting"] = (prob["soft_voting"] >= .5).astype(int)
    if "hard_voting" in strategies:
        pred["hard_voting"] = (np.mean([proba[n] >= .5 for n in members], axis=0) > .5).astype(int)
        prob["hard_voting"] = None
    if "stacking" in strategies and oof is not None:
        idx = [names.index(n) for n in members]
        meta = LogisticRegression(max_iter=3000).fit(oof[:, idx], ytr)
        prob["stacking"] = meta.predict_proba(np.column_stack([proba[n] for n in members]))[:, 1]
        pred["stacking"] = (prob["stacking"] >= .5).astype(int)
    return pred, prob


def choose_members(base_cv: dict, names, tol: float = 0.01, min_members: int = 3) -> list[str]:
    """Voting members = base learners whose CV accuracy is within `tol` of the best (at least `min_members`)."""
    order = sorted(names, key=lambda n: -base_cv[n])
    best = base_cv[order[0]]
    members = [n for n in order if base_cv[n] >= best - tol]
    return members if len(members) >= min_members else order[:min_members]


def grouped_cv_compare(X, y, groups, names, strategies, seed, folds=5, repeats=1, log=print, member_tol=0.01):
    """Group-aware CV on training data. Base learners are fitted once per fold; voting members are then chosen
    from the base learners' CV accuracy and all ensembles are scored from the stored fold outputs."""
    store = []
    for r in range(repeats):
        for k, (tr, te) in enumerate(grouped_splits(y, groups, folds, seed + r)):
            proba, oof = _base_fold(X[tr], y[tr], groups[tr], X[te], names, seed, folds, with_oof="stacking" in strategies)
            store.append((y[te], proba, oof, y[tr]))
            log(f"      repeat {r + 1} fold {k + 1}: " + " | ".join(f"{MODEL_LABELS[n].split()[0]} {accuracy_score(y[te], proba[n] >= .5):.4f}" for n in names))
    base_cv = {n: float(np.mean([accuracy_score(yt, p[n] >= .5) for yt, p, _, _ in store])) for n in names}
    members = choose_members(base_cv, names, member_tol)
    scores: dict = {}
    for yt, proba, oof, ytr in store:
        pred, prob = _combine(proba, oof, ytr, names, members, strategies)
        for n in pred:
            scores.setdefault(n, []).append(metrics(yt, pred[n], prob[n]))
    out = {"_members": members}
    for n, lst in scores.items():
        df = pd.DataFrame(lst)
        out[n] = {f"cv_{c}": float(df[c].mean()) for c in df.columns} | {f"cv_{c}_std": float(df[c].std()) for c in df.columns}
    return out


def nested_grouped_cv(X_df: pd.DataFrame, y, groups, make_selector, names, strategy, seed, folds=5, repeats=2, log=print,
                      members=None) -> dict:
    """Whole pipeline (feature selection + ensemble) re-run inside every grouped fold. `members` are the voting
    members chosen on the training data of the main split."""
    members = members or names
    rows, pool_y, pool_p = [], [], []
    for r in range(repeats):
        for k, (tr, te) in enumerate(grouped_splits(y, groups, folds, seed + r)):
            sel = make_selector().fit(X_df.iloc[tr].reset_index(drop=True), pd.Series(y[tr]))
            cols = sel.result.selected
            base, _ = _base_fold(X_df.iloc[tr][cols].to_numpy(float), y[tr], groups[tr], X_df.iloc[te][cols].to_numpy(float),
                                 members, seed, folds)
            pred, proba = _combine(base, None, y[tr], members, members, [strategy])
            m = metrics(y[te], pred[strategy], proba[strategy]) | {"k": len(cols)}
            rows.append(m)
            if r == 0:
                pool_y.append(y[te]); pool_p.append(pred[strategy])
            log(f"      repeat {r + 1} fold {k + 1}: k={len(cols):3d} acc {m['accuracy']:.4f} F1 {m['f1']:.4f} AUC {m['roc_auc']:.4f}")
    df = pd.DataFrame(rows)
    out = {c: float(df[c].mean()) for c in ["accuracy", "precision", "recall", "f1", "roc_auc", "mcc", "fpr", "k"]}
    out |= {f"{c}_std": float(df[c].std()) for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
    yy, pp = np.concatenate(pool_y), np.concatenate(pool_p)
    tn, fp, fn, tp = confusion_matrix(yy, pp, labels=[0, 1]).ravel()
    out |= {"folds": len(df), "pooled_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "per_fold": rows}
    return out
