"""
indexer.py
- Reads HTML files saved by spider (crawler/output).
- Extracts title and cleaned text, builds TF-IDF matrix.
- Produces:
    - indexer/artifacts/doc_map.json  (list ordered by doc index)
      each entry: {"doc_id":"doc_0","filename":"...","path":"...","title":"...","snippet":"...","url":"..."}
    - indexer/artifacts/inverted_index.json (term -> {doc_id: weight})
    - indexer/artifacts/tfidf_matrix.npz  (scipy sparse)
    - indexer/artifacts/vectorizer.joblib
Usage:
python indexer/indexer.py
"""

import os
import glob
import json
import re
from datetime import datetime

from bs4 import BeautifulSoup
import numpy as np
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import joblib


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__)))
CRAWLER_OUTPUT = os.path.abspath(os.path.join(BASE_DIR, "..", "crawler", "output"))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

METADATA_PATH = os.path.join(CRAWLER_OUTPUT, "metadata.json")
DOC_MAP_PATH = os.path.join(ARTIFACTS_DIR, "doc_map.json")
INVERTED_PATH = os.path.join(ARTIFACTS_DIR, "inverted_index.json")
VECTORIZER_PATH = os.path.join(ARTIFACTS_DIR, "vectorizer.joblib")
TFIDF_PATH = os.path.join(ARTIFACTS_DIR, "tfidf_matrix.npz")


def load_metadata():
    if not os.path.exists(METADATA_PATH):
        raise RuntimeError(f"Metadata file not found at {METADATA_PATH}. Run crawler first.")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_text_and_title(html_path):
    with open(html_path, "rb") as f:
        soup = BeautifulSoup(f, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return title, text


def clean_for_index(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_snippet(text, query_terms=None, max_len=300):
    if not text:
        return ""
    if query_terms:
        lowered = text.lower()
        sentences = re.split(r'(?<=[.!?])\s+', text)
        for s in sentences:
            for q in query_terms:
                if q.lower() in s.lower():
                    s_clean = re.sub(r'\s+', ' ', s).strip()
                    return s_clean[:max_len]
    return text[:max_len]


def build_index():
    metadata = load_metadata()
    filenames = sorted(metadata.keys())
    docs = []
    doc_map = []
    for i, fname in enumerate(filenames):
        path = metadata[fname]["path"]
        title, text = extract_text_and_title(path)
        cleaned = clean_for_index(text)
        docs.append(cleaned)
        doc_id = f"doc_{i}"
        snippet = make_snippet(text)
        doc_map.append({
            "doc_id": doc_id,
            "filename": fname,
            "path": path,
            "title": title or metadata[fname].get("title", ""),
            "snippet": snippet,
            "url": metadata[fname].get("url", "")
        })

    if not docs:
        raise RuntimeError("No documents found to index. Check crawler output.")

    vectorizer = TfidfVectorizer(max_df=0.9, min_df=1, ngram_range=(1,2), max_features=20000, stop_words='english')
    tfidf = vectorizer.fit_transform(docs)
    tfidf = normalize(tfidf, norm='l2', axis=1)

    feature_names = vectorizer.get_feature_names_out()

    inverted = {}
    for term_idx, term in enumerate(feature_names):
        col = tfidf[:, term_idx].toarray().ravel()
        nz = np.where(col > 0)[0]
        postings = {}
        for doc_idx in nz:
            doc_id = f"doc_{doc_idx}"
            postings[doc_id] = float(col[doc_idx])
        if postings:
            inverted[term] = postings

    with open(DOC_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(doc_map, f, indent=2, ensure_ascii=False)

    with open(INVERTED_PATH, "w", encoding="utf-8") as f:
        json.dump(inverted, f, indent=2, ensure_ascii=False)

    joblib.dump(vectorizer, VECTORIZER_PATH)
    save_npz(TFIDF_PATH, tfidf)

    print("[DONE] Saved artifacts to:", ARTIFACTS_DIR)
    print(" - doc_map:", DOC_MAP_PATH)
    print(" - inverted_index:", INVERTED_PATH)
    print(" - vectorizer:", VECTORIZER_PATH)
    print(" - tfidf_matrix:", TFIDF_PATH)


if __name__ == "__main__":
    build_index()
