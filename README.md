# PhishXplain: Explainable Phishing Website Detection
### An Explainable Phishing Website Detection System Using Feature Selection and Ensemble Machine Learning

PhishXplain decides whether a website is **phishing** or **legitimate** from lexical, URL-related and host-based features, keeps only the most informative features, predicts with a **soft-voting ensemble** and explains every decision with **SHAP**. Typed URLs are analysed in real time without ever opening the (possibly malicious) page.

| | |
|---|---|
| Dataset | Web page phishing detection dataset (Hannousse & Yahiouche, 2021): 11,430 URLs (5,715 phishing / 5,715 legitimate), 87 features |
| Evaluation | **Nested group-aware 5-fold CV × 2** on all URLs: identical feature rows (174 duplicates) never sit in both training and test |
| Results (full model) | Accuracy **97.03%** · Precision **0.9710** · Recall **0.9695** · F1 **0.9702** · ROC-AUC **0.9950** |
| Hold-out test | 2,286 URLs: accuracy **96.98%** (95% CI 96.3%–97.6%), F1 0.9698 |
| Final model | **Soft-voting ensemble** of CatBoost, Hist. Gradient Boosting, Random Forest, Extra Trees (members chosen from 6 learners by CV accuracy) |
| Features | Full model **60 of 87** (31.0% fewer) · Live model **50 of 58** URL + host features |
| Live model (typed URLs) | Nested CV accuracy **94.27%**; URL-only fallback (no WHOIS/DNS) hold-out accuracy **91.56%** |

---

## 1. Quick start (models already trained)

```bash
# Python 3.10 – 3.13
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt

python app.py                   # open http://127.0.0.1:5001
```

**One-click alternative:** `scripts\run_all.bat` (Windows) or `bash scripts/run_all.sh` (Linux/macOS).

WHOIS/DNS lookups need internet access. Without it (or if you tick *Offline mode*), the app automatically uses the URL-only model and says so on the result page. Set `live.online_lookups: false` in `config.yaml` for a fully offline demo.

## 2. Full reproduction

```bash
python scripts/validate_extractor.py   # check our URL feature extractor against the dataset values
python train.py                        # full pipeline (about 30–40 min on a laptop)
python train.py --fast                 # quick check (1 nested repeat, no stacking / ablation)
python -m pytest -q tests              # 30 automated tests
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
curl -X POST http://127.0.0.1:5001/api/predict -H "Content-Type: application/json" -d "{\"url\": \"http://example.com/login\"}"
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
The dataset has 56 URL-based, 24 page-content and 7 external-service features (Google index, page rank, web traffic). Content features require downloading the suspicious page and external ones need third-party services, so the web app cannot compute them for a typed URL.

* **Full model** – all dataset features; used for the benchmark results and for dataset-format rows/CSVs.
* **Live model** – the 58 features the app computes itself: URL text + WHOIS/DNS host features.
* **URL-only model** – fallback when WHOIS/DNS cannot be reached (the dataset's "unknown" host codes are strongly associated with phishing, so using them offline would bias the result).

Our extractor reproduces the dataset's URL feature values with **99.91%** mean agreement (47/53 features identical on every URL; see `results/extractor_validation.csv`).

## 6. Results (`results/metrics.json`)

**Full model** (CV = group-aware 5-fold CV on training URLs; Test = group-aware hold-out of 2,286 URLs):

| Model | CV Acc (± std) | Test Acc | Test Precision | Test Recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|
| **Soft-Voting Ensemble (final)** | 0.9705 ± 0.0070 | 0.9698 | 0.9719 | 0.9676 | 0.9698 | 0.9950 |
| Stacking Ensemble | 0.9697 ± 0.0075 | 0.9689 | 0.9718 | 0.9659 | 0.9688 | 0.9950 |
| CatBoost | 0.9694 ± 0.0060 | 0.9724 | 0.9754 | 0.9694 | 0.9724 | 0.9955 |
| Hist. Gradient Boosting | 0.9678 ± 0.0045 | 0.9668 | 0.9684 | 0.9650 | 0.9667 | 0.9957 |
| Hard-Voting Ensemble | 0.9673 ± 0.0062 | 0.9703 | 0.9778 | 0.9624 | 0.9700 | – |
| Random Forest | 0.9637 ± 0.0053 | 0.9654 | 0.9658 | 0.9650 | 0.9654 | 0.9933 |
| Extra Trees | 0.9633 ± 0.0090 | 0.9646 | 0.9674 | 0.9615 | 0.9645 | 0.9938 |
| k-NN | 0.9435 ± 0.0066 | 0.9440 | 0.9471 | 0.9405 | 0.9438 | 0.9818 |
| Logistic Regression | 0.9432 ± 0.0043 | 0.9401 | 0.9443 | 0.9353 | 0.9398 | 0.9821 |

**Live model:**

| Model | CV Acc (± std) | Test Acc | Test Precision | Test Recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|
| Hard-Voting Ensemble | 0.9401 ± 0.0052 | 0.9466 | 0.9482 | 0.9449 | 0.9465 | – |
| **Soft-Voting Ensemble (final)** | 0.9399 ± 0.0035 | 0.9453 | 0.9442 | 0.9466 | 0.9454 | 0.9878 |
| CatBoost | 0.9383 ± 0.0084 | 0.9401 | 0.9436 | 0.9361 | 0.9398 | 0.9855 |
| Hist. Gradient Boosting | 0.9373 ± 0.0028 | 0.9453 | 0.9457 | 0.9449 | 0.9453 | 0.9856 |
| Extra Trees | 0.9301 ± 0.0039 | 0.9344 | 0.9374 | 0.9309 | 0.9342 | 0.9840 |
| Random Forest | 0.9272 ± 0.0066 | 0.9374 | 0.9363 | 0.9388 | 0.9375 | 0.9829 |
| k-NN | 0.8870 ± 0.0093 | 0.8985 | 0.9085 | 0.8863 | 0.8973 | 0.9596 |
| Logistic Regression | 0.8631 ± 0.0079 | 0.8631 | 0.8857 | 0.8338 | 0.8589 | 0.9352 |

* **Nested group-aware CV (headline):** full model accuracy 97.03% ± 0.31, F1 0.9702, ROC-AUC 0.9950; live model accuracy 94.27%, F1 0.9426.
* **Unseen registered domains:** folds grouped by registered domain (6,635 domains), so no test website's domain appears in training: accuracy 95.37% ± 0.77, F1 0.9533.

**Feature-group ablation** (soft voting, group-aware 5-fold CV):

| Feature set | Features | Accuracy |
|---|---|---|
| URL-based only | 56 | 91.70% ± 0.43 |
| URL + page content | 80 | 94.69% ± 0.19 |
| Live set (URL + host) | 58 | 94.36% ± 0.28 |
| URL + external services | 63 | 97.04% ± 0.20 |
| All 87 features | 87 | 97.15% ± 0.34 |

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
