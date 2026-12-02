"""
PhishXplain - end-to-end training pipeline
==========================================
    python train.py            # full pipeline (about 60-75 minutes on a laptop)
    python train.py --fast     # quick check (fewer folds, no stacking, no ablation)

For each of the two models
    full : all 87 dataset features   -> reported benchmark results
    live : 58 URL + host features    -> used by the web app for typed URLs (no page visit needed)
the pipeline runs  M1 data input -> M3 feature selection -> M4 voting ensemble -> evaluation -> M5 SHAP,
then the feature-group ablation and an unseen-domain robustness check.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import tldextract
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from src import evaluation as ev
from src.config import CONFIG, resolve
from src.data_input import feature_groups, grouped_holdout, load_dataset
from src.ensemble import (MODEL_LABELS, base_models, bootstrap_ci, evaluate, grouped_cv_compare, grouped_splits,
                          make_ensemble, metrics, nested_grouped_cv)
from src.explainability import ShapExplainer
from src.feature_selection import HybridFeatureSelector

warnings.filterwarnings("ignore")
FIG = resolve(CONFIG["paths"]["figures_dir"])
RES = resolve(CONFIG["paths"]["results_dir"])
MOD = resolve(CONFIG["paths"]["models_dir"])
SEED = CONFIG["project"]["random_state"]
NAMES = CONFIG["ensemble"]["base_models"]
FINAL = CONFIG["ensemble"]["final_strategy"]


def banner(t):
    print("\n" + "=" * 78 + f"\n  {t}\n" + "=" * 78, flush=True)


def f4(v):
    return f"{v:.4f}"


def run_model(kind: str, split, groups_all, fast: bool, metrics_out: dict):
    tag = "FULL (87 dataset features)" if kind == "full" else "LIVE (URL + host features)"
    banner(f"[{kind.upper()}] MODULE 1 - data input  ·  {tag}")
    ds = load_dataset(kind)
    for k, v in ds.report.items():
        print(f"   {k:<26} {v}")
    tr, te = split
    X, y = ds.X, ds.y.to_numpy()
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y[tr], y[te], groups_all[tr]
    shared = len(set(groups_all[tr]) & set(groups_all[te]))
    print(f"   group-aware hold-out: train {len(tr):,} | test {len(te):,} (phishing {int(yte.sum()):,}) | shared duplicate groups = {shared}")

    banner(f"[{kind.upper()}] MODULE 3 - hybrid feature selection")
    t0 = time.perf_counter()
    sel = HybridFeatureSelector().fit(Xtr.reset_index(drop=True), pd.Series(ytr))
    r = sel.result
    print(f"   {r.n_raw} -> {r.n_after_filter} after variance/support filter -> {len(r.selected)} selected "
          f"({r.details['reduction_pct']}% fewer) [{time.perf_counter() - t0:.0f}s]")
    print(r.k_curve.to_string(index=False, float_format=f4))
    r.ranking.to_csv(RES / f"{kind}_feature_ranking.csv", index=False)
    r.k_curve.to_csv(RES / f"{kind}_feature_selection_curve.csv", index=False)

    banner(f"[{kind.upper()}] MODULE 4 - voting ensemble (group-aware CV on training URLs)")
    strategies = ["soft_voting", "hard_voting"] + (["stacking"] if (kind == "full" and not fast) else [])
    Xtr_s, Xte_s = Xtr[r.selected].to_numpy(float), Xte[r.selected].to_numpy(float)
    t0 = time.perf_counter()
    cvsum = grouped_cv_compare(Xtr_s, ytr, gtr, NAMES, strategies, SEED, folds=CONFIG["data"]["cv_folds"], repeats=1,
                               member_tol=CONFIG["ensemble"]["member_tolerance"])
    members = cvsum.pop("_members")
    print(f"   grouped CV done in {time.perf_counter() - t0:.0f}s | voting members (within "
          f"{CONFIG['ensemble']['member_tolerance'] * 100:.0f}% of the best base learner): {', '.join(MODEL_LABELS[m] for m in members)}")
    fitted, tsec = {}, {}
    b = base_models(SEED)
    for n in NAMES:
        t0 = time.perf_counter(); fitted[n] = clone(b[n]).fit(Xtr_s, ytr); tsec[n] = time.perf_counter() - t0
    for s in strategies:
        est = make_ensemble(s, members, SEED, cv=grouped_splits(ytr, gtr, 5, SEED) if s == "stacking" else None)
        t0 = time.perf_counter(); fitted[s] = est.fit(Xtr_s, ytr); tsec[s] = time.perf_counter() - t0
    rows = []
    for n, mdl in fitted.items():
        rows.append({**evaluate(mdl, Xte_s, yte), **cvsum[n], "model": n, "label": MODEL_LABELS[n], "train_seconds": tsec[n],
                     "is_ensemble": n in strategies, "selected": n == FINAL})
    res = pd.DataFrame(rows)
    print("\n   (cv_* = group-aware CV on training URLs; others = hold-out test)\n" +
          res[["label", "cv_accuracy", "cv_accuracy_std", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False, float_format=f4))
    final = fitted[FINAL]
    ci = bootstrap_ci(final, Xte_s, yte)
    best = res[res.model == FINAL].iloc[0].to_dict()
    print(f"   final model: {MODEL_LABELS[FINAL]} | hold-out accuracy {best['accuracy']:.4f} (95% CI {ci['accuracy_ci95'][0]:.4f}-{ci['accuracy_ci95'][1]:.4f})")
    res.to_csv(RES / f"{kind}_model_comparison.csv", index=False)

    banner(f"[{kind.upper()}] Headline - nested group-aware CV of the complete pipeline on all {len(y):,} URLs")
    t0 = time.perf_counter()
    nested = nested_grouped_cv(X, y, groups_all, HybridFeatureSelector, NAMES, FINAL, SEED, folds=CONFIG["data"]["cv_folds"],
                               repeats=1 if fast else CONFIG["data"]["nested_repeats"], members=members)
    print(f"   nested CV ({nested['folds']} folds, {time.perf_counter() - t0:.0f}s): accuracy {nested['accuracy']:.4f} +/- {nested['accuracy_std']:.4f} | "
          f"precision {nested['precision']:.4f} | recall {nested['recall']:.4f} | F1 {nested['f1']:.4f} | AUC {nested['roc_auc']:.4f} | mean k {nested['k']:.0f}")

    banner(f"[{kind.upper()}] MODULE 5 - SHAP explainability")
    t0 = time.perf_counter()
    bg = pd.DataFrame(Xtr_s, columns=r.selected)
    explainer = ShapExplainer(final, bg, r.selected)
    sample = pd.DataFrame(Xte_s, columns=r.selected).sample(min(60 if fast else CONFIG["explainability"]["global_samples"], len(Xte_s)), random_state=SEED)
    sv = explainer.shap_values(sample)
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=r.selected).sort_values(ascending=False)
    t_glob = time.perf_counter() - t0
    t1 = time.perf_counter(); explainer.explain_one(sample.iloc[[0]]); t_local = time.perf_counter() - t1
    print(f"   global SHAP on {len(sample)} URLs in {t_glob:.0f}s; one local explanation {t_local:.2f}s")
    print("   top-10:\n" + mean_abs.head(10).to_string(float_format=f4))
    mean_abs.rename("mean_abs_shap").to_csv(RES / f"{kind}_shap_global_importance.csv")

    p = "" if kind == "full" else "live_"
    ev.k_curve(r.k_curve, len(r.selected), FIG / f"{p}03_feature_selection_curve.png", f"Feature-selection curve ({kind} model)")
    ev.top_features(r.ranking, 20, FIG / f"{p}04_top_features.png")
    ev.cv_comparison(res, FIG / f"{p}05_cv_model_comparison.png")
    ev.confusion(best, MODEL_LABELS[FINAL], FIG / f"{p}06_confusion_matrix.png")
    ev.roc(fitted, MODEL_LABELS, Xte_s, yte, FINAL, FIG / f"{p}07_roc_curves.png")
    ev.nested_folds(nested, FIG / f"{p}08_nested_cv_folds.png", f"Nested group-aware CV per fold ({kind} model)")
    ev.shap_global_bar(mean_abs, FIG / f"{p}09_shap_global_importance.png")
    ev.shap_beeswarm(sv, FIG / f"{p}10_shap_beeswarm.png")

    bundle = {"model": final, "model_name": FINAL, "kind": kind, "feature_names": r.selected, "all_features": list(X.columns),
              "background": bg.sample(min(CONFIG["explainability"]["background_samples"], len(bg)), random_state=SEED),
              "test_metrics": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in best.items()},
              "nested_cv": {k: v for k, v in nested.items() if k != "per_fold"}, "members": members,
              "trained": datetime.now().isoformat(timespec="seconds")}
    joblib.dump(bundle, MOD / f"{kind}_model.joblib", compress=3)
    metrics_out[kind] = {"dataset": ds.report, "split": {"train": int(len(tr)), "test": int(len(te)), "shared_groups": shared,
                                                          "test_phishing": int(yte.sum()), "test_legitimate": int((yte == 0).sum())},
                         "feature_selection": {"n_raw": r.n_raw, "n_after_filter": r.n_after_filter, "n_selected": len(r.selected),
                                               **r.details, "selected": r.selected},
                         "models": res.to_dict(orient="records"), "final_test": {**best, **ci}, "nested_cv": nested,
                         "voting_members": members,
                         "shap": {"global_samples": len(sample), "global_seconds": t_glob, "local_seconds": t_local,
                                  "top10": mean_abs.head(10).to_dict()}}
    return ds, sel, fitted, members


def run_url_only(split, groups_all, out: dict):
    """Fallback model for the web app when WHOIS/DNS lookups are unavailable (URL string features only)."""
    banner("[URL-ONLY] fallback model (53 URL-string features, used when WHOIS/DNS cannot be queried)")
    ds = load_dataset("url_only")
    tr, te = split
    X, y = ds.X, ds.y.to_numpy()
    sel = HybridFeatureSelector().fit(X.iloc[tr].reset_index(drop=True), pd.Series(y[tr]))
    cols = sel.result.selected
    cv = grouped_cv_compare(X.iloc[tr][cols].to_numpy(float), y[tr], groups_all[tr], NAMES, [FINAL], SEED, folds=5, repeats=1,
                            log=lambda *a: None, member_tol=CONFIG["ensemble"]["member_tolerance"])
    members = cv.pop("_members")
    model = make_ensemble(FINAL, members, SEED).fit(X.iloc[tr][cols].to_numpy(float), y[tr])
    r = evaluate(model, X.iloc[te][cols].to_numpy(float), y[te])
    print(f"   {len(cols)} features | CV accuracy {cv[FINAL]['cv_accuracy']:.4f} | hold-out accuracy {r['accuracy']:.4f} F1 {r['f1']:.4f} AUC {r['roc_auc']:.4f}")
    bg = X.iloc[tr][cols].sample(CONFIG["explainability"]["background_samples"], random_state=SEED).reset_index(drop=True)
    joblib.dump({"model": model, "model_name": FINAL, "kind": "url_only", "feature_names": cols, "background": bg,
                 "test_metrics": {k: float(v) for k, v in r.items()}, "cv_accuracy": cv[FINAL]["cv_accuracy"]},
                MOD / "url_only_model.joblib", compress=3)
    out["url_only"] = {"n_selected": len(cols), "cv_accuracy": cv[FINAL]["cv_accuracy"], "cv_accuracy_std": cv[FINAL]["cv_accuracy_std"],
                       "test": {k: float(v) for k, v in r.items()}}


def main(fast=False):
    for d in (FIG, RES, MOD):
        d.mkdir(parents=True, exist_ok=True)
    for f in FIG.glob("*.png"):
        f.unlink()
    T0 = time.perf_counter()
    out = {"generated": datetime.now().isoformat(timespec="seconds"), "dataset_name": "Web page phishing detection (Hannousse & Yahiouche, 2021)"}
    live_ds = load_dataset("live")                 # coarser duplicate groups -> used for every split
    groups_all = live_ds.groups.to_numpy()
    split = grouped_holdout(live_ds)
    full_ds = load_dataset("full")
    out["dataset"] = full_ds.report
    ev.dataset_overview(full_ds.report, FIG / "01_dataset_overview.png")
    try:
        out["extractor_validation"] = json.load(open(RES / "extractor_validation.json"))
    except OSError:
        pass

    _, sel_full, fitted_full, members_full = run_model("full", split, groups_all, fast, out)
    run_model("live", split, groups_all, fast, out)
    run_url_only(split, groups_all, out)
    ev.full_vs_live(out["full"]["nested_cv"], out["live"]["nested_cv"], FIG / "11_full_vs_live.png")

    if not fast:
        banner("Ablation - contribution of feature groups (soft voting, group-aware 5-fold CV, all URLs)")
        grp = feature_groups(list(full_ds.X.columns))
        y = full_ds.y.to_numpy()
        rows = []
        for name, cols in [("URL-based only", grp["url"]), ("URL + page content", grp["url"] + grp["content"]),
                           ("Live set (URL + host)", grp["live"]), ("URL + external services", grp["url"] + grp["external"]),
                           ("All 87 features", list(full_ds.X.columns))]:
            accs = []
            for tr, te in grouped_splits(y, groups_all, 5, SEED):
                m = make_ensemble("soft_voting", members_full, SEED).fit(full_ds.X.iloc[tr][cols].to_numpy(float), y[tr])
                accs.append((m.predict(full_ds.X.iloc[te][cols].to_numpy(float)) == y[te]).mean())
            rows.append({"setting": name, "n_features": len(cols), "cv_accuracy": float(np.mean(accs)), "cv_accuracy_std": float(np.std(accs))})
            print(f"   {name:<26} {len(cols):>3} features: accuracy {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
        out["ablation"] = rows
        ev.group_ablation(rows, FIG / "12_feature_group_ablation.png")

        banner("Robustness - URLs from registered domains never seen in training (full model, selected features)")
        ex = tldextract.TLDExtract(suffix_list_urls=())
        dom = full_ds.urls.map(lambda u: (lambda e: f"{e.domain}.{e.suffix}")(ex(u))).to_numpy()
        cols = sel_full.result.selected
        accs, f1s = [], []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, dom):
            m = make_ensemble("soft_voting", members_full, SEED).fit(full_ds.X.iloc[tr][cols].to_numpy(float), y[tr])
            pr = m.predict(full_ds.X.iloc[te][cols].to_numpy(float))
            mm = metrics(y[te], pr)
            accs.append(mm["accuracy"]); f1s.append(mm["f1"])
        out["unseen_domains"] = {"accuracy": float(np.mean(accs)), "accuracy_std": float(np.std(accs)), "f1": float(np.mean(f1s)),
                                     "registered_domains": int(len(set(dom)))}
        print("   unseen-domain accuracy {accuracy:.4f} +/- {accuracy_std:.4f} | F1 {f1:.4f} ({registered_domains} registered domains)".format(**out["unseen_domains"]))

    banner("Saving")
    te = split[1]
    demo = full_ds.X.iloc[te].copy()
    demo.insert(0, "url", full_ds.urls.iloc[te].values)
    demo["status"] = np.where(full_ds.y.iloc[te].values == 1, "phishing", "legitimate")
    demo.to_csv(resolve("data/samples/test_urls_holdout.csv"), index=False)
    demo[["url", "status"]].sample(60, random_state=SEED).to_csv(resolve("data/samples/sample_url_list.csv"), index=False)
    out["total_seconds"] = time.perf_counter() - T0
    with open(RES / "metrics.json", "w") as fh:
        json.dump(out, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"   models -> {MOD}\n   metrics -> {RES / 'metrics.json'}\n\nDONE in {out['total_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(**vars(ap.parse_args()))
