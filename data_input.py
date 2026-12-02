"""
MODULE 1 - URL Input & Validation (+ dataset loading)
=====================================================
Responsibilities
  * Load the labelled phishing dataset, validate its structure and report data quality.
  * Group exact duplicate feature vectors so that a duplicate can never sit in both the training and the
    test data (group-aware splitting).
  * Define the feature groups: URL-based (56), page-content (24), external-service (7) and the LIVE set
    (features the web application can compute itself from a typed URL).
  * Validate and normalise a URL entered by a user before it is analysed.
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import CONFIG, resolve
from .url_features import LIVE_FEATURES, URL_FEATURES


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series                 # 1 = phishing, 0 = legitimate
    urls: pd.Series
    groups: pd.Series            # hash of the feature vector (identical rows share a group)
    report: dict = field(default_factory=dict)


def feature_groups(columns: list[str]) -> dict:
    cols = list(columns)
    i_content, i_external = cols.index("nb_hyperlinks"), cols.index("whois_registered_domain")
    return {"url": cols[:i_content], "content": cols[i_content:i_external], "external": cols[i_external:],
            "live": [c for c in LIVE_FEATURES if c in cols], "url_only": [c for c in URL_FEATURES if c in cols]}


def _hash_rows(X: pd.DataFrame) -> pd.Series:
    arr = np.ascontiguousarray(X.to_numpy(dtype=np.float64))
    return pd.Series([hashlib.md5(r.tobytes()).hexdigest()[:16] for r in arr], index=X.index)


def load_dataset(feature_set: str = "full", path: str | None = None) -> Dataset:
    cfg = CONFIG["data"]
    df = pd.read_csv(resolve(path or cfg["csv"]))
    missing = {cfg["url_column"], cfg["label_column"]} - set(df.columns)
    if missing:
        raise ValueError(f"dataset is missing columns {missing}")
    feats = [c for c in df.columns if c not in (cfg["url_column"], cfg["label_column"])]
    groups = feature_groups(feats)
    cols = feats if feature_set == "full" else groups[feature_set]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    n_missing = int(X.isna().sum().sum())
    X = X.fillna(0)
    y = (df[cfg["label_column"]].str.lower() == cfg["positive_label"]).astype(int)
    g = _hash_rows(X)
    gs = pd.DataFrame({"g": g, "y": y}).groupby("g")["y"].agg(["nunique", "size"])
    constant = [c for c in cols if X[c].nunique() <= 1]
    rep = {"source": cfg["csv"], "feature_set": feature_set, "n_samples": int(len(df)), "n_features": len(cols),
           "n_phishing": int(y.sum()), "n_legitimate": int((y == 0).sum()), "missing_values": n_missing,
           "duplicate_urls": int(df[cfg["url_column"]].duplicated().sum()),
           "duplicate_feature_rows": int(len(df) - len(gs)), "unique_feature_vectors": int(len(gs)),
           "conflicting_vectors": int((gs["nunique"] > 1).sum()), "constant_features": constant,
           "n_url_features": len(groups["url"]), "n_content_features": len(groups["content"]),
           "n_external_features": len(groups["external"]), "n_live_features": len(groups["live"])}
    return Dataset(X=X, y=y, urls=df[cfg["url_column"]].astype(str), groups=g, report=rep)


def grouped_holdout(ds: Dataset, folds: int = 5, seed: int | None = None):
    """Stratified 80/20 split in which identical feature vectors are never split between train and test."""
    seed = CONFIG["project"]["random_state"] if seed is None else seed
    y, g = ds.y.to_numpy(), ds.groups.to_numpy()
    splits = list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))
    tr, te = min(splits, key=lambda s: abs(y[s[1]].mean() - y.mean()))
    return np.sort(tr), np.sort(te)


# ------------------------------------------------------------------------------------------- user URL input
_URL_OK = re.compile(r"^[a-z][a-z0-9+\-.]*://", re.I)


class InvalidURL(ValueError):
    pass


def validate_url(raw: str) -> str:
    """Normalise and validate a user-supplied URL. Raises InvalidURL with a readable message."""
    url = (raw or "").strip().strip("'\"<>")
    if not url:
        raise InvalidURL("Please enter a URL.")
    if len(url) > 2048:
        raise InvalidURL("URL is longer than 2,048 characters.")
    if re.search(r"\s", url.strip()):
        url = url.replace(" ", "%20")
    if not _URL_OK.match(url):
        url = "http://" + url
    s = urlsplit(url)
    if s.scheme.lower() not in ("http", "https"):
        raise InvalidURL(f"Only http/https URLs can be analysed (got '{s.scheme}').")
    host = s.hostname or ""
    if not host or ("." not in host and host != "localhost"):
        raise InvalidURL("The URL has no valid host name (e.g. example.com).")
    try:
        host.encode("idna")
    except UnicodeError as exc:
        raise InvalidURL("The host name contains invalid characters.") from exc
    return url


def read_user_csv(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(file_bytes.decode("utf-8-sig", errors="replace")))
    if df.empty:
        raise ValueError("The uploaded CSV file is empty.")
    return df
