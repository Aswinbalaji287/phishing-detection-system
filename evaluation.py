"""Result figures (results/figures) - palette matches the review slides."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402

NAVY, BLUE, TEAL, GREEN, ORANGE, PURPLE, RED, GREY = (
    "#182A48", "#2D68B0", "#2A8C8C", "#3A7D5A", "#D9822B", "#6B4FA0", "#C0392B", "#8A94A6")
PHISH, LEGIT = "#C0392B", "#2D68B0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.titlecolor": NAVY, "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": .25})


def _save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def dataset_overview(rep: dict, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    ax[0].bar(["Legitimate", "Phishing"], [rep["n_legitimate"], rep["n_phishing"]], color=[LEGIT, PHISH], width=.55)
    for i, v in enumerate([rep["n_legitimate"], rep["n_phishing"]]):
        ax[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")
    ax[0].set_title(f"Balanced classes ({rep['n_samples']:,} URLs)")
    ax[0].grid(axis="x", visible=False)
    g = [rep["n_url_features"], rep["n_content_features"], rep["n_external_features"]]
    ax[1].barh(["URL-based", "Page content", "External services"], g, color=[BLUE, TEAL, ORANGE], height=.5)
    for i, v in enumerate(g):
        ax[1].text(v, i, f" {v}", va="center", fontweight="bold")
    ax[1].set_title("87 features by group")
    ax[1].set_xlim(0, max(g) * 1.2)
    ax[1].grid(axis="y", visible=False)
    return _save(fig, path)


def k_curve(curve: pd.DataFrame, chosen_k: int, path, title="Feature-selection curve"):
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.plot(curve.k, curve.cv_accuracy, "-o", color=BLUE, lw=2, ms=5)
    ax.fill_between(curve.k, curve.cv_accuracy - curve.cv_accuracy_std, curve.cv_accuracy + curve.cv_accuracy_std, color=BLUE, alpha=.12)
    sel = curve[curve.k == chosen_k].iloc[0]
    ax.scatter([chosen_k], [sel.cv_accuracy], s=160, color=ORANGE, zorder=5, label=f"selected k = {chosen_k}")
    ax.set_xlabel("Number of top-ranked features (k)")
    ax.set_ylabel("CV accuracy (training data)")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, path)


def top_features(ranking: pd.DataFrame, n: int, path):
    top = ranking.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * n + 1))
    colors = [PHISH if p > l else LEGIT for p, l in zip(top.mean_phishing, top.mean_legitimate)]
    ax.barh(top.feature, top.rf_importance, color=colors)
    ax.set_xlabel("Random-Forest importance  (red = higher in phishing, blue = higher in legitimate)")
    ax.set_title(f"Top {n} features by consensus rank (chi2 + MI + RF)")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def cv_comparison(df: pd.DataFrame, path):
    d = df.sort_values("cv_accuracy")
    fig, ax = plt.subplots(figsize=(8, 3.9))
    y = np.arange(len(d))
    ax.barh(y, d.cv_accuracy, xerr=d.cv_accuracy_std, color=[ORANGE if s else (PURPLE if e else TEAL) for s, e in zip(d.selected, d.is_ensemble)],
            error_kw={"ecolor": "#555", "capsize": 3, "lw": 1})
    for i, (v, sd) in enumerate(zip(d.cv_accuracy, d.cv_accuracy_std)):
        ax.text(v + sd + .001, i, f"{v * 100:.2f}%", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([("★ " if s else "") + lbl for lbl, s in zip(d.label, d.selected)])
    ax.set_xlim(max(0.8, (d.cv_accuracy - d.cv_accuracy_std).min() - .01), 1.0)
    ax.set_xlabel("Accuracy, mean ± std over group-aware 5-fold CV × 2")
    ax.set_title("Model comparison (full feature model)")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def confusion(r: dict, label: str, path):
    cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else NAVY)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Legitimate", "Phishing"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Legitimate", "Phishing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.grid(False)
    ax.set_title(f"Confusion matrix - {label}")
    return _save(fig, path)


def roc(models: dict, labels: dict, X, y, highlight: str, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    pal = [BLUE, TEAL, GREEN, ORANGE, PURPLE, GREY, RED, NAVY, "#A0522D"]
    for (name, m), c in zip(models.items(), pal):
        if not hasattr(m, "predict_proba") or getattr(m, "voting", "soft") == "hard":
            continue
        fpr, tpr, _ = roc_curve(y, m.predict_proba(X)[:, 1])
        ax.plot(fpr, tpr, color=NAVY if name == highlight else c, lw=3 if name == highlight else 1.2,
                label=f"{labels[name]} (AUC {auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#bbb", lw=1)
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title("ROC curves - hold-out test")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    return _save(fig, path)


def nested_folds(nested: dict, path, title):
    df = pd.DataFrame(nested["per_fold"])
    fig, ax = plt.subplots(figsize=(8, 3.3))
    x = np.arange(len(df))
    for col, c, mk in [("accuracy", BLUE, "o"), ("f1", GREEN, "s"), ("roc_auc", PURPLE, "^")]:
        ax.plot(x, df[col], f"-{mk}", color=c, label=f"{col.replace('_', '-').upper() if col != 'accuracy' else 'Accuracy'} (mean {nested[col]:.4f})")
    ax.set_xticks(x); ax.set_xticklabels([f"R{i // 5 + 1}F{i % 5 + 1}" for i in x], fontsize=8)
    ax.set_ylim(max(0.85, df[["accuracy", "f1"]].min().min() - .01), 1.002)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return _save(fig, path)


def group_ablation(rows: list, path):
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh(d.setting[::-1], d.cv_accuracy[::-1], xerr=d.cv_accuracy_std[::-1], color=[GREEN if "All" in s else BLUE for s in d.setting[::-1]], capsize=3)
    for i, (v, e) in enumerate(zip(d.cv_accuracy[::-1], d.cv_accuracy_std[::-1])):
        ax.text(v + e + .003, i, f"{v * 100:.2f}%", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(max(.8, d.cv_accuracy.min() - .03), 1.0)
    ax.set_xlabel("Accuracy, soft-voting ensemble (group-aware 5-fold CV)")
    ax.set_title("Contribution of feature groups")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def shap_global_bar(mean_abs: pd.Series, path, n=15, title="Global feature importance - SHAP on the voting ensemble"):
    s = mean_abs.sort_values(ascending=False).head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.3 * n + 1))
    ax.barh(s.index, s.values, color=PURPLE)
    ax.set_xlabel("mean |SHAP value| (average impact on phishing probability)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def shap_beeswarm(expl, path, n=15, title="SHAP summary: red = high feature value, blue = low"):
    import shap
    plt.figure()
    shap.plots.beeswarm(expl, max_display=n, show=False, plot_size=(8, 0.33 * n + 1.2))
    plt.title(title, color=NAVY, fontweight="bold")
    return _save(plt.gcf(), path)


def local_explanation(expl: dict, path_or_buf, title: str, n=10):
    top = expl["top"][:n][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(top) + 1.2))
    vals = [c["shap"] for c in top]

    def fv(v):
        return str(int(v)) if float(v).is_integer() else f"{v:.2f}"
    ax.barh([f"{c['short']} = {fv(c['value'])}" for c in top], vals, color=[PHISH if v > 0 else LEGIT for v in vals])
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:+.3f} ", va="center", ha="left" if v > 0 else "right", fontsize=8)
    ax.axvline(0, color="#555", lw=.8)
    lim = max(abs(min(vals + [0])), abs(max(vals + [0]))) * 1.35 or .1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("SHAP contribution to phishing probability  (red -> phishing, blue -> legitimate)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.savefig(path_or_buf, format="png", facecolor="white")
    plt.close(fig)


def full_vs_live(full: dict, live: dict, path):
    fig, ax = plt.subplots(figsize=(7, 3.3))
    m = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(m))
    ax.bar(x - .2, [full[k] for k in m], .38, color=GREEN, label="Full model (87 dataset features)")
    ax.bar(x + .2, [live[k] for k in m], .38, color=BLUE, label="Live model (58 URL + host features)")
    for i, k in enumerate(m):
        ax.text(i - .2, full[k], f"{full[k]:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + .2, live[k], f"{live[k]:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(.85, 1.01)
    ax.set_title("Nested CV: full model vs live URL model")
    ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.32))
    ax.grid(axis="x", visible=False)
    return _save(fig, path)
