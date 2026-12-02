"""
Command-line prediction (no web browser needed)

    python predict.py --url "http://secure-login.example-bank.xyz/verify"
    python predict.py --url "https://www.wikipedia.org" --offline          # skip WHOIS/DNS -> URL-only model
    python predict.py --csv data/samples/sample_url_list.csv --offline     # list of URLs
    python predict.py --csv data/samples/test_urls_holdout.csv --out results/batch_predictions.csv   # dataset rows (full model)
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

from src.predictor import PhishDetector

warnings.filterwarnings("ignore")


def show(r: dict):
    print("\n" + "=" * 70)
    print(f" URL          : {r['url']}")
    print(f" VERDICT      : {r['label']}   phishing probability = {r['probability'] * 100:.1f}%   risk = {r['risk']}")
    print(f" Model        : {r['model_note']} ({r['n_features']} features)")
    if r.get("host_info"):
        h = r["host_info"]
        print(f" Host         : {h.get('registered_domain')} | DNS: {h.get('dns')} | WHOIS: {h.get('whois')}")
    print(" Ensemble     : " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in r["members"].items()))
    if "explanation" in r:
        print(f" SHAP base    : {r['explanation']['base_value']:.3f}")
        print(" Top reasons  :")
        for c in r["explanation"]["top"][:8]:
            arrow = "-> PHISHING  " if c["shap"] > 0 else "-> legitimate"
            print(f"    {c['short']:<30} value {c['value']:>9.3f}  {c['shap']:+.4f} {arrow}")
        print(" " + r["narrative"])
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description="PhishXplain - explainable phishing website detection")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--url", help="a website URL to check")
    g.add_argument("--csv", help="CSV with a 'url' column, or dataset-format rows (87 feature columns)")
    ap.add_argument("--offline", action="store_true", help="no WHOIS/DNS lookups (URL-only model)")
    ap.add_argument("--out", help="where to save batch results (CSV mode)")
    ap.add_argument("--no-explain", action="store_true", help="skip the SHAP explanation")
    a = ap.parse_args()
    det = PhishDetector()
    if a.url:
        show(det.analyse_url(a.url, online=not a.offline, explain=not a.no_explain))
    else:
        res, mode = det.analyse_table(pd.read_csv(a.csv, low_memory=False), online=not a.offline)
        print(f"mode: {mode}\n")
        print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}", max_colwidth=70))
        if "correct" in res:
            print(f"\nAccuracy on labelled rows: {res.correct.mean():.4f} ({len(res)} rows)")
        if a.out:
            res.to_csv(a.out, index=False)
            print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
