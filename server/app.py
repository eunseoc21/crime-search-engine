"""
app.py
Flask server that loads TF-IDF artifacts (indexer/artifacts) and serves:
- GET / : search page
- POST /search or GET /search?query=... : perform search
- CSV upload (first column or 'query' header)
- /output/<filename> : serve saved HTML with rewritten internal wiki links pointing to local saved files when available.

Usage:
python app.py
"""

import os
import json
import math
from flask import Flask, render_template, request, redirect, url_for, flash, abort
from werkzeug.utils import secure_filename
import joblib
import numpy as np
from sklearn.metrics.pairwise import linear_kernel
from scipy.sparse import load_npz
import pandas as pd
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "indexer", "artifacts")
CRAWLER_OUTPUT = os.path.join(BASE_DIR, "crawler", "output")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DOC_MAP_PATH = os.path.join(ARTIFACTS_DIR, "doc_map.json")
VECTORIZER_PATH = os.path.join(ARTIFACTS_DIR, "vectorizer.joblib")
TFIDF_PATH = os.path.join(ARTIFACTS_DIR, "tfidf_matrix.npz")

ALLOWED_EXT = {"csv"}

app = Flask(__name__, template_folder="templates")
app.secret_key = "dev-secret"

def load_artifacts():
    if not os.path.exists(DOC_MAP_PATH) or not os.path.exists(VECTORIZER_PATH) or not os.path.exists(TFIDF_PATH):
        raise RuntimeError("Index artifacts missing. Run indexer first.")
    doc_map = json.load(open(DOC_MAP_PATH, "r", encoding="utf-8"))
    vectorizer = joblib.load(VECTORIZER_PATH)
    tfidf = load_npz(TFIDF_PATH)
    return doc_map, vectorizer, tfidf

try:
    doc_map, vectorizer, tfidf_matrix = load_artifacts()
    filename_to_docid = {d["filename"]: d["doc_id"] for d in doc_map}
    docid_to_meta = {d["doc_id"]: d for d in doc_map}
except Exception as e:
    print("[ERROR] Failed to load search artifacts:", e)
    raise

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def validate_query(q):
    if q is None:
        return False, "No query provided."
    q = str(q).strip()
    if not q:
        return False, "Please enter a non-empty query."
    if len(q) > 500:
        return False, "Query too long (max 500 chars)."
    return True, q

def rank_query(query, top_k=10):
    q_vec = vectorizer.transform([query])
    sims = linear_kernel(q_vec, tfidf_matrix).ravel()
    if np.all(np.isnan(sims)):
        sims = np.zeros_like(sims)
    top_idx = np.argsort(sims)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(top_idx, start=1):
        doc_id = f"doc_{idx}"
        meta = docid_to_meta.get(doc_id, {})
        results.append({
            "rank": rank,
            "doc_id": doc_id,
            "filename": meta.get("filename", ""),
            "title": meta.get("title", "") or meta.get("filename",""),
            "snippet": meta.get("snippet", "")[:400],
            "score": float(round(float(sims[idx]), 6)) if not math.isnan(float(sims[idx])) else 0.0,
            "path": meta.get("path", ""),
            "url": meta.get("url", "")
        })
    return results

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", query="", error=None, results=None)

@app.route("/search", methods=["GET", "POST"])
def search():
    if request.method == "GET":
        q = request.args.get("query", "").strip()
        if not q:
            return render_template("index.html", query="", error=None, results=None)
        valid, val = validate_query(q)
        if not valid:
            return render_template("index.html", query=q, error=val, results=None)
        results = rank_query(val, top_k=10)
        return render_template("results.html", query=q, results=results, batches=None)
    else:
        if 'file' in request.files and request.files['file'].filename != "":
            f = request.files['file']
            filename = secure_filename(f.filename)
            if not allowed_file(filename):
                flash("Only CSV files allowed.")
                return redirect(url_for("home"))
            saved = os.path.join(UPLOAD_FOLDER, filename)
            f.save(saved)
            try:
                df = pd.read_csv(saved, dtype=str).fillna("")
                if "query" in df.columns:
                    queries = df["query"].astype(str).tolist()
                else:
                    queries = df.iloc[:, 0].astype(str).tolist()
            except Exception as e:
                flash(f"Failed to parse CSV: {e}")
                return redirect(url_for("home"))
            batches = []
            for q in queries:
                q = q.strip()
                if not q:
                    continue
                valid, val = validate_query(q)
                if not valid:
                    batches.append({"query": q, "error": val, "results": []})
                else:
                    res = rank_query(val, top_k=10)
                    batches.append({"query": q, "results": res})
            return render_template("results.html", batches=batches, query="", results=None)
        else:
            q = request.form.get("query", "").strip()
            valid, val = validate_query(q)
            if not valid:
                return render_template("index.html", query=q, error=val, results=None)
            results = rank_query(val, top_k=int(request.form.get("top_k", 10)))
            return render_template("results.html", query=q, results=results, batches=None)

@app.route("/output/<path:filename>")
def serve_output(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(CRAWLER_OUTPUT, safe_name)
    if not os.path.isfile(file_path):
        abort(404, description=f"File not found: {safe_name}")

    with open(file_path, "rb") as f:
        soup = BeautifulSoup(f, "lxml")

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/wiki/"):
            abs_url = urljoin("https://en.wikipedia.org", href)
            target_filename = None
            for meta in doc_map:
                if meta.get("url") and meta["url"].split("#")[0].endswith(href):
                    target_filename = meta.get("filename")
                    break
                if meta.get("url") and meta["url"].split("?")[0].endswith(href):
                    target_filename = meta.get("filename")
                    break
            if target_filename:
                a["href"] = url_for('serve_output', filename=target_filename)
            else:
                a["href"] = abs_url
        else:
            parsed = urlparse(href)
            if not parsed.scheme and not href.startswith("#"):
                base_url = None
                for meta in doc_map:
                    if meta.get("filename") == safe_name:
                        base_url = meta.get("url")
                        break
                if base_url:
                    a["href"] = urljoin(base_url, href)
                else:
                    a["href"] = href

    return str(soup)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
