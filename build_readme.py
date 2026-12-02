"""Fill README.md and docs/DELIVERABLES.md with the numbers from results/metrics.json
    python scripts/build_readme.py [n_tests]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
m = json.load(open(ROOT / "results" / "metrics.json"))
d, F, L, U, ev = m["dataset"], m["full"], m["live"], m["url_only"], m["extractor_validation"]
fs, ls, nx, nl, t = F["feature_selection"], L["feature_selection"], F["nested_cv"], L["nested_cv"], F["final_test"]
NT = sys.argv[1] if len(sys.argv) > 1 else "all"
LBL = {"random_forest": "Random Forest", "extra_trees": "Extra Trees", "hist_gradient_boosting": "Hist. Gradient Boosting",
       "catboost": "CatBoost", "logistic_regression": "Logistic Regression", "knn": "k-NN"}
members = ", ".join(LBL[x] for x in F["voting_members"])
P = lambda v, k=2: f"{v * 100:.{k}f}%"  # noqa: E731


def table(models):
    rows = ["| Model | CV Acc (± std) | Test Acc | Test Precision | Test Recall | Test F1 | Test AUC |", "|---|---|---|---|---|---|---|"]
    for r in sorted(models, key=lambda r: -r["cv_accuracy"]):
        name = f"**{r['label']} (final)**" if r["selected"] else r["label"]
        auc = f"{r['roc_auc']:.4f}" if r["roc_auc"] == r["roc_auc"] else "–"
        rows.append(f"| {name} | {r['cv_accuracy']:.4f} ± {r['cv_accuracy_std']:.4f} | {r['accuracy']:.4f} | {r['precision']:.4f} | "
                    f"{r['recall']:.4f} | {r['f1']:.4f} | {auc} |")
    return "\n".join(rows)


abl = "\n".join(f"| {a['setting']} | {a['n_features']} | {P(a['cv_accuracy'])} ± {a['cv_accuracy_std'] * 100:.2f} |" for a in m.get("ablation", []))
ud = m.get("unseen_domains")
ud_line = (f"* **Unseen registered domains:** folds grouped by registered domain ({ud['registered_domains']:,} domains), so no test "
           f"website's domain appears in training: accuracy {P(ud['accuracy'])} ± {ud['accuracy_std'] * 100:.2f}, F1 {ud['f1']:.4f}.") if ud else ""

readme = f"""# PhishXplain: Explainable Phishing Website Detection
### An Explainable Phishing Website Detection System Using Feature Selection and Ensemble Machine Learning

PhishXplain decides whether a website is **phishing** or **legitimate** from lexical, URL-related and host-based features, keeps only the most informative features, predicts with a **soft-voting ensemble** and explains every decision with **SHAP**. Typed URLs are analysed in real time without ever opening the (possibly malicious) page.

| | |
|---|---|
| Dataset | Web page phishing detection dataset (Hannousse & Yahiouche, 2021): {d['n_samples']:,} URLs ({d['n_phishing']:,} phishing / {d['n_legitimate']:,} legitimate), {d['n_features']} features |
| Evaluation | **Nested group-aware 5-fold CV × {nx['folds'] // 5}** on all URLs: identical feature rows ({d['duplicate_feature_rows']} duplicates) never sit in both training and test |
| Results (full model) | Accuracy **{P(nx['accuracy'])}** · Precision **{nx['precision']:.4f}** · Recall **{nx['recall']:.4f}** · F1 **{nx['f1']:.4f}** · ROC-AUC **{nx['roc_auc']:.4f}** |
| Hold-out test | {F['split']['test']:,} URLs: accuracy **{P(t['accuracy'])}** (95% CI {P(t['accuracy_ci95'][0], 1)}–{P(t['accuracy_ci95'][1], 1)}), F1 {t['f1']:.4f} |
| Final model | **Soft-voting ensemble** of {members} (members chosen from 6 learners by CV accuracy) |
| Features | Full model **{fs['n_selected']} of {fs['n_raw']}** ({fs['reduction_pct']:.1f}% fewer) · Live model **{ls['n_selected']} of {ls['n_raw']}** URL + host features |
| Live model (typed URLs) | Nested CV accuracy **{P(nl['accuracy'])}**; URL-only fallback (no WHOIS/DNS) hold-out accuracy **{P(U['test']['accuracy'])}** |

---

## 1. Quick start (models already trained)

```bash
# Python 3.10 – 3.13
python -m venv .venv
.venv\\Scripts\\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt

python app.py                   # open http://127.0.0.1:5001
```

**One-click alternative:** `scripts\\run_all.bat` (Windows) or `bash scripts/run_all.sh` (Linux/macOS).

WHOIS/DNS lookups need internet access. Without it (or if you tick *Offline mode*), the app automatically uses the URL-only model and says so on the result page. Set `live.online_lookups: false` in `config.yaml` for a fully offline demo.

## 2. Full reproduction

```bash
python scripts/validate_extractor.py   # check our URL feature extractor against the dataset values
python train.py                        # full pipeline (about 30–40 min on a laptop)
python train.py --fast                 # quick check (1 nested repeat, no stacking / ablation)
python -m pytest -q tests              # {NT} automated tests
python scripts/regenerate_figures.py   # redraw most figures from saved results
python scripts/take_screenshots.py     # screenshots of the running app (needs Playwright)
```

`train.py` writes `models/full_model.joblib`, `models/live_model.joblib`, `models/url_only_model.joblib`, `results/metrics.json`, `results/*.csv`, `results/training_log.txt` and the figures in `results/figures/`.

## 3. Command-line prediction & REST API

```bash
python predict.py --url "http://secure-login.paypal.com.account-verify.xyz/signin"
python predict.py --url "https://www.wikipedia.org" --offline
python predict.py --csv data/samples/sample_url_list.csv --offline --no-explain
python predict.py --csv data/samples/test_urls_holdout.csv --no-explain     # dataset rows -> full model
```
```bash
curl -X POST http://127.0.0.1:5001/api/predict -H "Content-Type: application/json" -d "{{\\"url\\": \\"http://example.com/login\\"}}"
```

## 4. Project structure

```
PhishXplain/
├── app.py                  # Module 6: Flask web interface + REST API
├── train.py                # End-to-end pipeline (Modules 1-5, nested CV, ablation, robustness)
├── predict.py              # Command-line predictor
├── config.yaml             # All settings (data, k candidates, models, SHAP sizes, lookups, port)
├── requirements.txt
├── src/
│   ├── data_input.py       # M1: dataset loading, duplicate groups, group-aware split, URL validation
│   ├── url_features.py     # M2: lexical / URL / host (WHOIS, DNS) feature extraction
│   ├── feature_selection.py# M3: support filter + Chi²/MI/RF consensus ranking + CV k-search
│   ├── ensemble.py         # M4: 6 base learners, soft / hard voting, stacking, grouped & nested CV
│   ├── explainability.py   # M5: permutation SHAP on the deployed ensemble
│   ├── predictor.py        # integration layer used by web app, CLI and REST
│   ├── feature_info.py     # description + group of all 87 features
│   ├── evaluation.py       # result figures
│   └── config.py
├── webapp/templates/*.html, webapp/static/style.css
├── data/raw/dataset_phishing.csv   # dataset
├── data/brands.txt                 # brand list for brand_in_subdomain / brand_in_path
├── data/samples/                   # hold-out rows, sample URL list
├── models/  results/  tests/  docs/  scripts/
```

## 5. Why two models?
The dataset has {d['n_url_features']} URL-based, {d['n_content_features']} page-content and {d['n_external_features']} external-service features (Google index, page rank, web traffic). Content features require downloading the suspicious page and external ones need third-party services, so the web app cannot compute them for a typed URL.

* **Full model** – all dataset features; used for the benchmark results and for dataset-format rows/CSVs.
* **Live model** – the {ls['n_raw']} features the app computes itself: URL text + WHOIS/DNS host features.
* **URL-only model** – fallback when WHOIS/DNS cannot be reached (the dataset's "unknown" host codes are strongly associated with phishing, so using them offline would bias the result).

Our extractor reproduces the dataset's URL feature values with **{P(ev['mean_agreement'])}** mean agreement ({ev['exact_features']}/{ev['features']} features identical on every URL; see `results/extractor_validation.csv`).

## 6. Results (`results/metrics.json`)

**Full model** (CV = group-aware 5-fold CV on training URLs; Test = group-aware hold-out of {F['split']['test']:,} URLs):

{table(F['models'])}

**Live model:**

{table(L['models'])}

* **Nested group-aware CV (headline):** full model accuracy {P(nx['accuracy'])} ± {nx['accuracy_std'] * 100:.2f}, F1 {nx['f1']:.4f}, ROC-AUC {nx['roc_auc']:.4f}; live model accuracy {P(nl['accuracy'])}, F1 {nl['f1']:.4f}.
{ud_line}

**Feature-group ablation** (soft voting, group-aware 5-fold CV):

| Feature set | Features | Accuracy |
|---|---|---|
{abl}

## 7. Suggested live-demo script (5 minutes)
1. **Dashboard:** nested-CV metrics of the full and live models; explain the two-model design.
2. **Analyse → example "Bank login on a look-alike host":** PHISHING; show the SHAP table, the member votes and host information.
3. **Analyse → type a real URL** (e.g. your university website): LEGITIMATE, with reasons.
4. **Dataset test URLs → Random phishing URL:** a hold-out row scored by the full model with its ground-truth label.
5. **Batch CSV → Run on the hold-out test set:** filter *Errors*, then click *Explain*.

## 8. Known limitations
* The live model is less accurate than the full model because page-content and external-service features are not computed for typed URLs.
* The dataset was collected in 2020; phishing tactics change, so the models should be retrained on fresh data periodically.
* WHOIS data is often private or rate-limited; when it fails the URL-only fallback is used.

## 9. Data sources & credits
* A. Hannousse, S. Yahiouche (2021). Towards benchmark datasets for machine learning based website phishing detection: an experimental study. *Engineering Applications of Artificial Intelligence*. DOI 10.1016/j.engappai.2021.104347. Dataset: Mendeley Data, DOI 10.17632/c2gw7fy2j4.3.
* SHAP (Lundberg & Lee, 2017), CatBoost (Prokhorenkova et al., 2018), scikit-learn, Flask.

## 10. Troubleshooting
| Problem | Fix |
|---|---|
| `full_model.joblib not found` | Run `python train.py` |
| `No module named catboost` / `whois` / `dns` | `pip install -r requirements.txt` |
| Port 5001 busy | Change `webapp.port` in `config.yaml` |
| `ModuleNotFoundError: src` | Run commands from the project root folder |
| WHOIS lookups slow or failing | Tick *Offline mode* or set `live.online_lookups: false` |
| A different scikit-learn version warns when loading the models | Re-run `python train.py` |
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")

deliv = f"""# Project 2: Expected Deliverables for Review 2
**An Explainable Phishing Website Detection System Using Feature Selection and Ensemble Machine Learning (PhishXplain)**

| # | Deliverable | Location | How to verify |
|---|---|---|---|
| D1 | **Review-2 presentation**: all 10 required sections, 12-paper literature survey, architecture, workflow, modules, implementation, results, screenshots | `docs/PhishXplain_Review2.pptx` | Title → Abstract → Introduction → Workflow → Existing System → Disadvantages → Literature Survey → Proposed System → Advantages → Module Description → Implementation → Deliverables → References |
| D2 | **Complete, functional source code**: 6 modules + integration layer | `src/`, `app.py`, `train.py`, `predict.py` | `python predict.py --url "https://www.wikipedia.org" --offline` prints a verdict |
| D3 | **Dataset, dependencies, configuration** | `data/raw/dataset_phishing.csv`, `data/brands.txt`, `data/samples/`, `requirements.txt`, `config.yaml` | `pip install -r requirements.txt` succeeds |
| D4 | **Trained models & results** | `models/` (full, live, URL-only, random-domain), `results/metrics.json`, `results/*.csv`, `results/figures/`, `results/training_log.txt` | Dashboard shows {P(nx['accuracy'])} accuracy (nested group-aware CV) |
| D5 | **Implementation of all proposed modules** | M1 `data_input.py` · M2 `url_features.py` · M3 `feature_selection.py` · M4 `ensemble.py` · M5 `explainability.py` · M6 `app.py` + `webapp/` | System & Modules page in the web app |
| D6 | **Integration into one working application** | `src/predictor.py` (used by web, CLI and REST) | Type a URL: features, verdict, member votes and SHAP explanation appear |
| D7 | **Testing, debugging & verification** | `tests/` ({NT} tests), `scripts/validate_extractor.py`, `results/training_log.txt` | `python -m pytest -q tests` → `{NT} passed` |
| D8 | **Execution instructions** | `README.md`, `scripts/run_all.bat`, `scripts/run_all.sh` | Follow README §1; the app opens at http://127.0.0.1:5001 |
| D9 | **Screenshots & results** | `docs/screenshots/`, `results/figures/` | Images match the live app |
| D10 | **Demonstration-ready folder** | the whole `PhishXplain/` folder (zip) | Unzip → install → `python app.py` → README §7 demo script |

## Mapping to the Review-1 modules
| Review-1 item | Delivered as |
|---|---|
| Module 1: URL input & validation | `validate_url` (scheme, host, length, IDNA) + dataset loader with duplicate groups |
| Module 2: Feature extraction (lexical, URL-related, host-based) | `url_features.py`: {ev['features']} URL features validated against the dataset ({P(ev['mean_agreement'])}) + 5 WHOIS/DNS host features |
| Module 3: Feature selection | Support filter + Chi² / MI / RF consensus ranking + CV-chosen k ({fs['n_selected']} of {fs['n_raw']} features) |
| Module 4: Ensemble classification (voting) | 6 base learners compared; soft voting over {members} (hard voting and stacking compared) |
| Module 5: SHAP explainability | Permutation SHAP on the ensemble, local + global |
| Module 6: Web interface (real-time URL analysis) | Flask web app + CLI + REST API |

## Improvements over Review 1 (to explain)
1. **Two models:** the dataset's content / external-service features cannot be computed for a typed URL, so a live model (URL + WHOIS/DNS) serves the app while the full model gives the benchmark results; a URL-only model is the offline fallback.
2. **Leak-free evaluation:** duplicate feature rows are never split between training and test; feature selection runs inside each fold (nested CV).
3. **Validated extractor:** every URL feature definition was checked against the dataset's own values.

## Before the review: checklist
- [ ] Fill in student names, register numbers, guide and department on slide 1
- [ ] Run `python -m pytest -q tests` on the demo laptop (expect {NT} passed)
- [ ] Check internet access for WHOIS/DNS (or set `live.online_lookups: false`)
- [ ] Start `python app.py` before presenting; keep http://127.0.0.1:5001 open
- [ ] Rehearse the 5-minute demo script (README §7); keep `docs/screenshots/` ready as a fallback
"""
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "DELIVERABLES.md").write_text(deliv, encoding="utf-8")
print("README.md and docs/DELIVERABLES.md written")
