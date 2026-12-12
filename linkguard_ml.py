"""
linkguard_ml.py -- Hybrid ML classifier (TF-IDF char n-grams + lexical features)
for LinkGuard, trained on PhiUSIIL Phishing URL Dataset.
"""
import ipaddress
import math
import os
import re
from collections import Counter
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd

import linkguard_core as lg

DEFAULT_MODEL_PATH = os.getenv("LINKGUARD_ML_MODEL", "models/linkguard_hybrid_ml.joblib")

FEATURE_COLUMNS = [
    "len_total", "len_host", "len_path",
    "n_dots_host", "n_labels", "n_hyphen_host", "n_digits_host",
    "digit_ratio", "n_at", "n_slash", "n_qmark", "n_eq", "n_amp", "n_pct",
    "is_ip", "punycode", "risky_tld", "tld_len",
    "entropy_host", "entropy_all", "sens_words", "brand_in_host",
    "longest_label", "has_path", "is_https",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _strip_url(u: str) -> str:
    u = re.sub(r"^https?://", "", u)
    return re.sub(r"^www\.", "", u)


def extract_lexical_features(url: str) -> dict:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path_q = (parsed.path or "") + (f"?{parsed.query}" if parsed.query else "")
    full_str = host + path_q
    labels = host.split(".") if host else []
    low = full_str.lower()

    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    tld = labels[-1] if labels else ""
    return {
        "len_total": len(full_str),
        "len_host": len(host),
        "len_path": len(path_q),
        "n_dots_host": host.count("."),
        "n_labels": len(labels),
        "n_hyphen_host": host.count("-"),
        "n_digits_host": sum(c.isdigit() for c in host),
        "digit_ratio": sum(c.isdigit() for c in full_str) / max(len(full_str), 1),
        "n_at": full_str.count("@"),
        "n_slash": path_q.count("/"),
        "n_qmark": path_q.count("?"),
        "n_eq": path_q.count("="),
        "n_amp": path_q.count("&"),
        "n_pct": full_str.count("%"),
        "is_ip": is_ip,
        "punycode": int("xn--" in host),
        "risky_tld": int(tld in lg.RISKY_TLDS),
        "tld_len": len(tld),
        "entropy_host": _entropy(host),
        "entropy_all": _entropy(full_str),
        "sens_words": sum(w in low for w in lg.SUSPICIOUS_WORDS),
        "brand_in_host": int(any(b in host for b in lg.BRANDS)),
        "longest_label": max((len(x) for x in labels), default=0),
        "has_path": int(len((parsed.path or "").strip("/")) > 0 or bool(parsed.query)),
        "is_https": int(parsed.scheme.lower() == "https"),
    }


def featurize_lexical(urls) -> np.ndarray:
    rows = [extract_lexical_features(u) for u in urls]
    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    return df.values.astype(np.float32)


class PhishingMLScorer:
    """Loads the trained hybrid TF-IDF + Lexical ML ensemble and predicts P(phishing)."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        self.model_path = model_path
        self.artifact = None
        self.loaded = False
        self.error = None
        self._load()

    def _load(self):
        if not self.model_path or not os.path.exists(self.model_path):
            self.error = f"Model file not found at '{self.model_path}'."
            return
        try:
            self.artifact = joblib.load(self.model_path)
            self.loaded = True
            self.error = None
        except Exception as exc:
            self.error = f"Failed to load ML model: {type(exc).__name__}: {exc}"

    def predict_proba(self, url: str) -> dict:
        if not self.loaded or self.artifact is None:
            return {
                "available": False,
                "probability": None,
                "model_name": "Unavailable",
                "error": self.error,
            }
        vec = self.artifact["tfidf_vectorizer"]
        lr = self.artifact["tfidf_lr"]
        rf = self.artifact["lexical_rf"]
        w_lr = self.artifact.get("weight_lr", 0.5)
        w_rf = self.artifact.get("weight_rf", 0.5)

        txt = [_strip_url(url)]
        X_tfidf = vec.transform(txt)
        X_lex = featurize_lexical([url])

        p_lr = float(lr.predict_proba(X_tfidf)[0, 1])
        p_rf = float(rf.predict_proba(X_lex)[0, 1])
        p_blend = w_lr * p_lr + w_rf * p_rf

        return {
            "available": True,
            "probability": round(p_blend, 4),
            "p_tfidf_lr": round(p_lr, 4),
            "p_lexical_rf": round(p_rf, 4),
            "model_name": self.artifact.get("model_name", "Hybrid TF-IDF LR + Lexical RF"),
            "recommended_med_threshold": self.artifact.get("med_threshold", 0.50),
            "recommended_high_threshold": self.artifact.get("high_threshold", 0.85),
            "error": None,
        }
```[cite: 10]

It builds on the heuristic constants and URL rules from `linkguard_core.py` and the lexical feature ideas from `linkguard_eval.py`[cite: 1, 3, 10]. Would you also like the full code for `linkguard.py` or the training script right here?
