"""M1 URL input/validation, M2 feature extraction, dataset loading and M3 feature selection."""
import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG, resolve
from src.data_input import InvalidURL, feature_groups, grouped_holdout, load_dataset, validate_url
from src.feature_selection import HybridFeatureSelector
from src.url_features import LIVE_FEATURES, URL_FEATURES, extract_live, host_features, load_brands, load_random_model, url_features

load_brands(resolve("data/brands.txt"))
load_random_model(resolve("models/random_domain_model.joblib"))


@pytest.fixture(scope="module")
def full():
    return load_dataset("full")


# ---------------- M1 ----------------
@pytest.mark.parametrize("raw,expected", [
    ("example.com", "http://example.com"),
    ("  https://www.example.com/path?q=1 ", "https://www.example.com/path?q=1"),
    ("HTTP://Example.com/a", "HTTP://Example.com/a"),
])
def test_validate_url_accepts(raw, expected):
    assert validate_url(raw).lower() == expected.lower()


@pytest.mark.parametrize("raw", ["", "   ", "ftp://example.com/file", "http://intranet", "not a url", "http://" + "a" * 3000 + ".com"])
def test_validate_url_rejects(raw):
    with pytest.raises(InvalidURL):
        validate_url(raw)


# ---------------- dataset ----------------
def test_dataset_shape_and_balance(full):
    assert full.X.shape == (11430, 87)
    assert int(full.y.sum()) == 5715
    assert full.X.isna().sum().sum() == 0


def test_feature_groups_partition(full):
    g = feature_groups(list(full.X.columns))
    assert len(g["url"]) + len(g["content"]) + len(g["external"]) == 87
    assert set(g["live"]) == set(LIVE_FEATURES) and len(g["live"]) == 58


def test_grouped_holdout_has_no_shared_groups():
    live = load_dataset("live")
    tr, te = grouped_holdout(live)
    g = live.groups.to_numpy()
    assert len(set(g[tr]) & set(g[te])) == 0
    assert 0.18 < len(te) / len(g) < 0.22


# ---------------- M2 ----------------
def test_extractor_matches_dataset(full):
    """Our extractor reproduces the dataset's own URL feature values (random 400-URL sample)."""
    df = pd.read_csv(resolve(CONFIG["data"]["csv"]))
    s = df.sample(400, random_state=1)
    ours = pd.DataFrame([url_features(u) for u in s["url"]])
    agree = np.mean([(np.isclose(ours[c].to_numpy(float), s[c].to_numpy(float), atol=1e-3)).mean() for c in URL_FEATURES])
    assert agree > 0.995


def test_url_features_known_values():
    f = url_features("http://192.168.10.5/paypal/login.php?user=a@b.com")
    assert f["ip"] == 1 and f["https_token"] == 1 and f["nb_at"] == 1
    g = url_features("https://www.example.com/")
    assert g["ip"] == 0 and g["https_token"] == 0 and g["length_url"] == len("https://www.example.com/")


def test_host_features_offline_uses_unknown_codes():
    f, info = host_features("http://example.com", online=False)
    assert set(f) == {"statistical_report", "whois_registered_domain", "domain_registration_length", "domain_age", "dns_record"}
    assert f["domain_age"] == -1 and f["dns_record"] == 1


def test_extract_live_complete():
    f, info = extract_live("https://secure-update.example.xyz/account/verify", online=False)
    assert set(LIVE_FEATURES) <= set(f)
    assert all(np.isfinite(float(f[c])) for c in LIVE_FEATURES)


# ---------------- M3 ----------------
def test_selector_reduces_and_ranks(full):
    idx = np.random.default_rng(0).choice(len(full.y), 2500, replace=False)
    X, y = full.X.iloc[idx].reset_index(drop=True), full.y.iloc[idx].reset_index(drop=True)
    sel = HybridFeatureSelector(candidate_k=[10, 20, 40], cv_folds=3).fit(X, y)
    r = sel.result
    assert r.n_after_filter < 87                       # constant / near-empty features removed
    assert len(r.selected) in (10, 20, 40)
    assert {"chi2", "mutual_info", "rf_importance", "consensus_rank"} <= set(r.ranking.columns)
    assert sel.transform(X).shape[1] == len(r.selected)
