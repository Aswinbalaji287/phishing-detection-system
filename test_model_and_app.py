"""M4 ensemble, M5 SHAP and M6 web app (all offline: no WHOIS/DNS)."""
import io
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG, resolve
from src.data_input import grouped_holdout, load_dataset

MOD = resolve(CONFIG["paths"]["models_dir"])
pytestmark = pytest.mark.skipif(not (MOD / "full_model.joblib").exists(), reason="run `python train.py` first")


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(MOD / "full_model.joblib")


@pytest.fixture(scope="module")
def det():
    from src.predictor import PhishDetector
    return PhishDetector()


@pytest.fixture(scope="module")
def client():
    import app as webapp
    webapp.CONFIG["live"]["online_lookups"] = False
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def test_holdout_accuracy_reproduced(bundle):
    """Saved model reproduces the reported hold-out accuracy on the same group-aware split."""
    full = load_dataset("full")
    tr, te = grouped_holdout(load_dataset("live"))
    X = full.X.iloc[te][bundle["feature_names"]].to_numpy(float)
    acc = (bundle["model"].predict(X) == full.y.to_numpy()[te]).mean()
    assert abs(acc - bundle["test_metrics"]["accuracy"]) < 1e-9
    assert acc > 0.95


def test_soft_voting_is_mean_of_members(bundle):
    m = bundle["model"]
    full = load_dataset("full")
    X = full.X.iloc[:20][bundle["feature_names"]].to_numpy(float)
    mean = np.mean([e.predict_proba(X)[:, 1] for e in m.estimators_], axis=0)
    assert np.allclose(m.predict_proba(X)[:, 1], mean)


def test_shap_additivity(det):
    full = load_dataset("full")
    row = full.X.iloc[5]
    r = det.analyse_row(row)
    ex = r["explanation"]
    assert abs(ex["prediction"] - r["probability"]) < 0.02          # base + sum(SHAP) == model output
    assert len(ex["top"]) > 0


def test_analyse_url_offline_uses_url_only_model(det):
    r = det.analyse_url("http://paypal.com.secure-login.verify-account.xyz/signin/update.php", online=False)
    assert r["label"] in ("PHISHING", "LEGITIMATE") and 0 <= r["probability"] <= 1
    assert r["model_kind"] in ("url_only", "live")
    assert r["chart_png"] and r["narrative"]


def test_obvious_cases(det):
    bad = det.analyse_url("http://192.168.0.7/www.paypal.com/webscr/login/verify-account.php?cmd=update", online=False, explain=False)
    good = det.analyse_url("https://www.wikipedia.org/", online=False, explain=False)
    assert bad["probability"] > good["probability"]
    assert bad["label"] == "PHISHING"


def test_batch_table_dataset_rows(det):
    df = pd.read_csv(resolve("data/samples/test_urls_holdout.csv")).head(200)
    res, mode = det.analyse_table(df)
    assert mode.startswith("full") and res.correct.mean() > 0.9


def test_batch_table_url_list_handles_invalid(det):
    df = pd.DataFrame({"url": ["https://www.wikipedia.org/", "ftp://bad", "http://login-verify.example.xyz/x"]})
    res, mode = det.analyse_table(df, online=False)
    assert res.prediction.tolist()[1] == "INVALID"


# ---------------- web app ----------------
def test_pages_render(client):
    for path in ["/", "/dashboard", "/about"]:
        r = client.get(path)
        assert r.status_code == 200, path


def test_url_flow(client):
    r = client.post("/analyze/url", data={"url": "http://secure-account-update.example.xyz/login"}, follow_redirects=True)
    assert r.status_code == 200 and b"SHAP" in r.data


def test_invalid_url_is_reported(client):
    r = client.post("/analyze/url", data={"url": "ftp://nothing"}, follow_redirects=True)
    assert r.status_code == 200 and b'class="alert"' in r.data


def test_api_predict(client):
    r = client.post("/api/predict", json={"url": "https://www.wikipedia.org/"})
    d = r.get_json()
    assert r.status_code == 200 and d["label"] in ("PHISHING", "LEGITIMATE") and "explanation" in d
    assert "chart_png" not in d
    assert client.post("/api/predict", json={"url": ""}).status_code == 400


def test_csv_upload(client):
    buf = io.BytesIO(b"url,status\nhttps://www.wikipedia.org/,legitimate\nhttp://192.168.1.1/paypal/login.php,phishing\n")
    r = client.post("/analyze/csv", data={"csv": (buf, "urls.csv")}, content_type="multipart/form-data", follow_redirects=True)
    assert r.status_code == 200 and b"Batch detection results" in r.data


def test_dataset_test_url(client):
    r = client.get("/analyze/test-url?cls=phishing", follow_redirects=True)
    assert r.status_code == 200 and b"Ground truth" in r.data
