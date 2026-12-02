"""Builds the two small assets used by the live URL feature extractor:
   data/brands.txt                  brand names (dataset brands + common phishing targets)
   models/random_domain_model.joblib character n-gram model reproducing the dataset's 'random_domain' labels
    python scripts/build_assets.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import tldextract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
ex = tldextract.TLDExtract(suffix_list_urls=())
d = pd.read_csv(ROOT / "data" / "raw" / "dataset_phishing.csv")
dom = d.url.map(lambda u: ex(u).domain.lower())
COMMON = ["paypal", "apple", "amazon", "netflix", "yahoo", "microsoft", "google", "facebook", "instagram", "whatsapp",
          "alibaba", "ebay", "chase", "wellsfargo", "bankofamerica", "dropbox", "outlook", "office", "adobe", "linkedin",
          "twitter", "dhl", "fedex", "usps", "steam", "spotify", "icloud", "hotmail", "gmail", "live", "skype", "visa",
          "mastercard", "americanexpress", "citibank", "hsbc", "santander", "itau", "bradesco", "orange", "att", "aol"]
brands = sorted(set(dom[d.domain_in_brand == 1]) | set(COMMON))
(ROOT / "data" / "brands.txt").write_text("\n".join(brands) + "\n", encoding="utf-8")
model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2),
                      LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))
acc = cross_val_score(model, dom, d.random_domain, cv=5).mean()
model.fit(dom, d.random_domain)
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "random_domain_model.joblib")
print(f"{len(brands)} brands written; random-domain model CV agreement {acc:.4f}")
