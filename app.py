"""
MODULE 6 - Web Interface (Flask)
================================
    python app.py      ->  open http://127.0.0.1:5001

Pages
  /             enter a URL (live analysis), pick a test URL from the dataset, or upload a CSV
  /result/<id>  verdict, phishing probability, risk band, ensemble votes, SHAP explanation, host info
  /batch/<id>   batch results (+ accuracy when the CSV has labels)
  /dashboard    benchmark results of the full / live models and all figures
  /about        architecture and modules
  /api/predict  JSON: {"url": "..."} -> verdict + explanation
"""
from __future__ import annotations

import json
import random
import uuid
from datetime import datetime

import pandas as pd
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_from_directory, url_for

from src.config import CONFIG, resolve
from src.data_input import InvalidURL, read_user_csv
from src.predictor import PhishDetector

app = Flask(__name__, template_folder="webapp/templates", static_folder="webapp/static")
app.config["MAX_CONTENT_LENGTH"] = CONFIG["webapp"]["max_upload_mb"] * 1024 * 1024
DET = PhishDetector()
FIG = resolve(CONFIG["paths"]["figures_dir"])
SAMPLES = resolve("data/samples")
RESULTS: dict[str, dict] = {}
BATCHES: dict[str, dict] = {}
HISTORY: list[dict] = []

EXAMPLES = [
    ("Bank login on a look-alike host", "http://secure-login.paypal.com.account-verify.xyz/signin/webscr?cmd=_login"),
    ("Brand in subdomain + IP-like token", "http://appleid.apple.com-app.es/update/3f9a1c2b7e"),
    ("Shortened link", "https://bit.ly/3xYzAbC"),
    ("University website", "https://www.ox.ac.uk/admissions"),
    ("News article", "https://www.bbc.com/news/technology"),
    ("Developer documentation", "https://docs.python.org/3/library/urllib.parse.html"),
]


def _store(r: dict) -> str:
    rid = uuid.uuid4().hex[:10]
    r["id"], r["time"] = rid, datetime.now().strftime("%H:%M:%S")
    RESULTS[rid] = r
    HISTORY.insert(0, {k: r[k] for k in ("id", "url", "label", "probability", "source", "time")})
    del HISTORY[30:]
    return rid


@app.context_processor
def globals_():
    return {"history": HISTORY, "full_n": len(DET.full.features), "live_n": len(DET.live.features),
            "online": CONFIG["live"]["online_lookups"]}


@app.route("/")
def index():
    return render_template("index.html", examples=EXAMPLES, error=request.args.get("error"))


@app.post("/analyze/url")
def analyze_url():
    raw = request.form.get("url", "")
    online = request.form.get("offline") != "1" and CONFIG["live"]["online_lookups"]
    try:
        r = DET.analyse_url(raw, online=online)
    except InvalidURL as exc:
        return redirect(url_for("index", error=str(exc)))
    return redirect(url_for("result", rid=_store(r)))


@app.get("/analyze/example/<int:i>")
def analyze_example(i):
    if not 0 <= i < len(EXAMPLES):
        abort(404)
    r = DET.analyse_url(EXAMPLES[i][1], online=CONFIG["live"]["online_lookups"])
    r["source"] = f"example: {EXAMPLES[i][0]}"
    return redirect(url_for("result", rid=_store(r)))


@app.get("/analyze/test-url")
def analyze_test_url():
    df = pd.read_csv(SAMPLES / "test_urls_holdout.csv")
    want = request.args.get("cls")
    if want in ("phishing", "legitimate"):
        df = df[df.status == want]
    row = df.sample(1, random_state=random.randint(0, 10**6)).iloc[0]
    r = DET.analyse_row(row)
    r["source"] = "held-out test URL (full model)"
    return redirect(url_for("result", rid=_store(r)))


@app.post("/analyze/csv")
def analyze_csv():
    f = request.files.get("csv")
    if not f or not f.filename:
        return redirect(url_for("index", error="Please choose a CSV file."))
    try:
        df = read_user_csv(f.read())
        if "url" in df.columns and len(df) > 500 and not all(c in df.columns for c in DET.full.features):
            df = df.head(500)
        res, mode = DET.analyse_table(df, online=False)
    except Exception as exc:  # noqa: BLE001
        return redirect(url_for("index", error=f"Could not process CSV: {exc}"))
    bid = uuid.uuid4().hex[:10]
    BATCHES[bid] = {"df": df, "res": res, "name": f.filename, "mode": mode}
    return redirect(url_for("batch", bid=bid))


@app.get("/analyze/sample-csv/<key>")
def analyze_sample_csv(key):
    files = {"holdout": ("test_urls_holdout.csv", "group-aware hold-out test set"),
             "urls": ("sample_url_list.csv", "60 URLs, features extracted from the URL text")}
    if key not in files:
        abort(404)
    fname, desc = files[key]
    df = pd.read_csv(SAMPLES / fname)
    if key == "urls":
        df = df[["url", "status"]]
    res, mode = DET.analyse_table(df, online=False)
    bid = uuid.uuid4().hex[:10]
    BATCHES[bid] = {"df": df, "res": res, "name": f"{fname} ({len(df):,} URLs: {desc})", "mode": mode}
    return redirect(url_for("batch", bid=bid))


@app.get("/result/<rid>")
def result(rid):
    return render_template("result.html", r=RESULTS.get(rid) or abort(404))


@app.get("/result/<rid>.json")
def result_json(rid):
    r = dict(RESULTS.get(rid) or abort(404))
    r.pop("chart_png", None)
    return jsonify(r)


@app.get("/batch/<bid>")
def batch(bid):
    b = BATCHES.get(bid) or abort(404)
    res = b["res"]
    s = {"n": len(res), "phishing": int((res.prediction == "PHISHING").sum()), "legitimate": int((res.prediction == "LEGITIMATE").sum())}
    if "correct" in res:
        s["accuracy"] = float(res.correct.mean())
    flt = request.args.get("filter", "all")
    view = res if flt == "all" else res[res.prediction == flt.upper()] if flt in ("phishing", "legitimate") else \
        res[~res.correct] if flt == "errors" and "correct" in res else res
    return render_template("batch.html", b=b, bid=bid, rows=view.reset_index().head(1000).to_dict(orient="records"), s=s, flt=flt)


@app.get("/batch/<bid>/row/<int:i>")
def batch_row(bid, i):
    b = BATCHES.get(bid) or abort(404)
    df = b["df"]
    if i >= len(df):
        abort(404)
    row = df.iloc[i]
    if all(c in df.columns for c in DET.full.features):
        r = DET.analyse_row(row)
    else:
        r = DET.analyse_url(str(row["url"]), online=False)
        if "status" in row:
            r["actual"] = str(row["status"]).upper()
    r["source"] = f"batch: {b['name']}"
    return redirect(url_for("result", rid=_store(r)))


@app.get("/batch/<bid>.csv")
def batch_csv(bid):
    b = BATCHES.get(bid) or abort(404)
    return Response(b["res"].to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=phishxplain_{bid}.csv"})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        r = DET.analyse_url(data.get("url", ""), online=bool(data.get("online", CONFIG["live"]["online_lookups"])),
                            explain=bool(data.get("explain", True)))
    except InvalidURL as exc:
        return jsonify({"error": str(exc)}), 400
    r.pop("chart_png", None)
    if "explanation" in r:
        r["explanation"] = {k: r["explanation"][k] for k in ("base_value", "prediction", "top")}
    return jsonify(r)


@app.get("/dashboard")
def dashboard():
    m = json.load(open(resolve(CONFIG["paths"]["results_dir"]) / "metrics.json"))
    return render_template("dashboard.html", m=m, figs=sorted(p.name for p in FIG.glob("*.png")))


@app.get("/figures/<path:name>")
def figures(name):
    return send_from_directory(FIG, name)


@app.get("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    print(f"\n  PhishXplain web app ->  http://{CONFIG['webapp']['host']}:{CONFIG['webapp']['port']}\n")
    app.run(host=CONFIG["webapp"]["host"], port=CONFIG["webapp"]["port"], debug=False)
