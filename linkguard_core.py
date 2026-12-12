"""
linkguard_core.py -- the URL-only heuristic from LinkGuard v5, extracted VERBATIM
from the uploaded linkguard.py (Streamlit UI, DNS, HTTP and threat-feed code removed).

Functions kept unchanged: normalize_url, registered_domain, brand_lookalike,
inspect_url, assess. Constants kept unchanged: KNOWN_DOMAINS, BRANDS,
SUSPICIOUS_WORDS, RISKY_TLDS, MULTI_SUFFIXES.
"""
import re
import ipaddress
import difflib
from urllib.parse import urlparse, urlunparse

KNOWN_DOMAINS = {
    "google.com", "youtube.com", "facebook.com", "instagram.com", "x.com",
    "twitter.com", "linkedin.com", "reddit.com", "github.com", "wikipedia.org",
    "amazon.com", "netflix.com", "spotify.com", "twitch.tv", "tiktok.com",
    "pinterest.com", "medium.com", "quora.com", "dropbox.com", "adobe.com",
    "microsoft.com", "apple.com", "openai.com", "chatgpt.com", "notion.so",
    "figma.com", "canva.com", "slack.com", "zoom.us", "discord.com",
    "steampowered.com", "imdb.com", "airbnb.com", "booking.com", "uber.com",
    "yelp.com", "indeed.com", "glassdoor.com", "coursera.org", "edx.org",
    "khanacademy.org", "udemy.com", "duolingo.com", "kaggle.com",
    "huggingface.co", "stackoverflow.com", "gitlab.com", "bitbucket.org",
    "vercel.com", "netlify.com", "digitalocean.com", "cloudflare.com",
    "shopify.com", "stripe.com", "paypal.com", "chase.com",
    "bankofamerica.com", "coinbase.com", "binance.com", "bbc.com", "cnn.com",
    "reuters.com", "nytimes.com", "theguardian.com", "aljazeera.com",
    "bloomberg.com", "forbes.com", "techcrunch.com", "wired.com", "apnews.com",
    "npr.org", "stanford.edu", "mit.edu", "harvard.edu", "ox.ac.uk",
    "cam.ac.uk", "gov.uk", "usa.gov", "nih.gov", "arena.ai", "perplexity.ai",
    "claude.ai", "replit.com", "supabase.com", "mongodb.com", "docker.com",
    "kubernetes.io", "npmjs.com", "pypi.org", "kraken.com", "gemini.com",
}
BRANDS = [
    "google", "microsoft", "apple", "amazon", "paypal", "netflix",
    "facebook", "instagram", "youtube", "whatsapp", "binance", "linkedin",
    "outlook", "dropbox", "coinbase", "dhl", "fedex", "wellsfargo",
    "bankofamerica", "icloud", "steam", "spotify", "adobe", "github", "stripe",
]
SUSPICIOUS_WORDS = {
    "login", "signin", "verify", "update", "secure", "account", "confirm",
    "password", "credential", "banking", "wallet", "recover", "suspend",
    "unlock", "billing", "invoice", "auth", "validate", "security",
}
RISKY_TLDS = {
    "xyz", "top", "click", "ml", "ga", "cf", "tk", "gq", "work",
    "buzz", "icu", "cyou", "cfd", "sbs", "pw",
}
MULTI_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "co.in", "com.br",
    "co.jp", "com.mx", "com.tr", "co.za", "com.sg", "com.pk", "co.nz",
}

def normalize_url(raw):
    raw = str(raw or "").strip()
    if not raw:
        raise ValueError("Please enter a website URL.")
    if any(ch.isspace() for ch in raw):
        raise ValueError("URL must not contain spaces.")
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")
    if not parsed.hostname:
        raise ValueError("The URL has no valid hostname.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing username/password credentials are not accepted.")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("The URL contains an invalid port.")
    if len(raw) > 2048:
        raise ValueError("URL is too long (maximum 2048 characters).")
    host = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
    if not host or ("." not in host and host != "localhost"):
        raise ValueError("Enter a complete domain, for example example.com.")
    netloc = host + (f":{port}" if port else "")
    return urlunparse((parsed.scheme.lower(), netloc, parsed.path or "/",
                       parsed.params, parsed.query, ""))

def registered_domain(host):
    host = (host or "").lower().rstrip(".")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    parts = host.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTI_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else host

def brand_lookalike(host):
    domain = registered_domain(host)
    label = domain.split(".")[0].lower()
    best_score, best_brand = 0.0, ""
    for brand in BRANDS:
        if label == brand:
            continue
        score = difflib.SequenceMatcher(None, label, brand).ratio()
        if score > best_score:
            best_score, best_brand = score, brand
    # Similarity is a weak signal, never proof. Use a deliberately high threshold.
    if len(label) >= 5 and best_score >= 0.92:
        return best_score, best_brand
    return 0.0, ""
def inspect_url(url):
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    domain = registered_domain(host)
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    flags, points = [], 0
    if parsed.scheme != "https":
        flags.append("Uses HTTP instead of HTTPS. This alone does not mean phishing.")
        points += 1
    if "@" in url:
        flags.append("Contains '@', which can obscure the actual destination.")
        points += 4
    try:
        ipaddress.ip_address(host)
        flags.append("Hostname is an IP address rather than a domain.")
        points += 4
    except ValueError:
        pass
    if "xn--" in host:
        flags.append("Uses punycode; inspect for international-character lookalikes.")
        points += 2
    if tld in RISKY_TLDS:
        flags.append(f".{tld} is a higher-abuse TLD, but is not automatically malicious.")
        points += 1
    words = sorted(word for word in SUSPICIOUS_WORDS if word in host)
    if words:
        flags.append("Potentially sensitive words in hostname: " + ", ".join(words))
        points += min(2, len(words))
    if host.count(".") >= 3:
        flags.append("Hostname has multiple subdomain levels; this can be legitimate.")
        points += 1
    similarity, brand = brand_lookalike(host)
    if brand:
        flags.append(f"Domain resembles '{brand}' ({similarity:.0%} text similarity); verify ownership.")
        points += 2
    known = domain in KNOWN_DOMAINS
    if known:
        flags.append("Registered domain is included in LinkGuard's small built-in known-domain list.")
    first_label = host.split(".")[0]
    if any(brand in first_label for brand in BRANDS) and not known:
        flags.append("A known brand name appears in the domain label; check for impersonation.")
    return {"host": host, "domain": domain, "tld": tld,
            "flags": flags, "points": points, "known": known}
def assess(reputation, signals, connectivity):
    if reputation["OpenPhish"] == "Match found":
        return "Phishing URL listed by OpenPhish", "error"
    if reputation["Google Safe Browsing"] == "Threat found":
        return "Threat reported by Google Safe Browsing", "error"
    match = re.match(r"(\\d+) malicious", reputation["VirusTotal"])
    if match and int(match.group(1)) > 0:
        return "Threat detected by VirusTotal", "error"
    if signals["points"] >= 5:
        return "High-risk URL indicators — investigate before opening", "error"
    if signals["points"] >= 2:
        return "Suspicious URL indicators — verify independently", "warning"
    if not connectivity["reachable"]:
        return "Unreachable / unknown — safety cannot be determined", "warning"
    if signals["known"]:
        return "Known domain is reachable — no threat found by configured checks", "success"
    return "Reachable — no known threat found; legitimacy remains unverified", "info"
```[cite: 1]

---

### `linkguard_eval.py` (Original / Unchanged)

```python
#!/usr/bin/env python3
"""
linkguard_eval.py -- evaluate LinkGuard's URL heuristic against real, public data
and compare it with a simple ML baseline.

No data is generated here: every URL comes from a published dataset or live feed
that YOU download (links in README.md). The script only reads, cleans, de-duplicates,
labels and evaluates.

Steps
  python linkguard_eval.py prepare  --phiusiil PhiUSIIL_Phishing_URL_Dataset.csv \
                                    [--tranco top-1m.csv --openphish feed.txt --n-legit 50000] \
                                    --out data/dataset.csv
  python linkguard_eval.py evaluate --data data/dataset.csv --outdir results/

Label convention in OUR dataset: 1 = phishing (positive class), 0 = legitimate.
(PhiUSIIL uses the opposite convention; prepare() flips it.)
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd

import linkguard_core as lg

SEED = 42
SUSPICIOUS_WORDS = lg.SUSPICIOUS_WORDS


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_norm(raw):
    """LinkGuard's own normaliser; returns None for URLs it would reject."""
    try:
        return lg.normalize_url(raw)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# PREPARE: assemble labelled dataset from real sources
# --------------------------------------------------------------------------- #
def load_phiusiil(path):
    df = pd.read_csv(path, usecols=["URL", "label"])
    # PhiUSIIL: label 1 = legitimate, 0 = phishing  ->  flip to 1 = phishing
    out = pd.DataFrame({"url": df["URL"].astype(str),
                        "label": (1 - df["label"]).astype(int),
                        "source": "PhiUSIIL"})
    return out


def load_tranco(path, n):
    # Tranco CSV: rank,domain (no header)
    df = pd.read_csv(path, header=None, names=["rank", "domain"], nrows=n)
    return pd.DataFrame({"url": "https://" + df["domain"].astype(str) + "/",
                         "label": 0, "source": f"Tranco_top{n}"})


def load_openphish(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        urls = [l.strip() for l in f if l.strip().startswith(("http://", "https://"))]
    return pd.DataFrame({"url": urls, "label": 1, "source": "OpenPhish"})


def load_phishtank(path):
    df = pd.read_csv(path, usecols=["url"])
    return pd.DataFrame({"url": df["url"].astype(str), "label": 1, "source": "PhishTank"})


def cmd_prepare(a):
    parts, manifest = [], {"created_utc": datetime.now(timezone.utc).isoformat(), "inputs": []}
    for name, path, loader in [
        ("PhiUSIIL", a.phiusiil, load_phiusiil),
        ("Tranco", a.tranco, lambda p: load_tranco(p, a.n_legit)),
        ("OpenPhish", a.openphish, load_openphish),
        ("PhishTank", a.phishtank, load_phishtank),
    ]:
        if path:
            d = loader(path)
            parts.append(d)
            manifest["inputs"].append({"name": name, "file": os.path.basename(path),
                                       "sha256": sha256_file(path), "rows_raw": len(d),
                                       "file_mtime_utc": datetime.fromtimestamp(
                                           os.path.getmtime(path), timezone.utc).isoformat()})
    if not parts:
        sys.exit("Give at least one source (see --help).")
    df = pd.concat(parts, ignore_index=True)
    n0 = len(df)

    df["url_norm"] = df["url"].map(safe_norm)
    invalid = int(df["url_norm"].isna().sum())
    df = df.dropna(subset=["url_norm"]).copy()
    df["host"] = df["url_norm"].map(lambda u: urlparse(u).hostname or "")
    df["domain"] = df["host"].map(lg.registered_domain)

    # exact duplicates (same normalised URL). If the same URL has BOTH labels, drop it entirely.
    conflict = df.groupby("url_norm")["label"].nunique()
    conflict_urls = set(conflict[conflict > 1].index)
    df = df[~df["url_norm"].isin(conflict_urls)]
    n_before_dedup = len(df)
    df = df.drop_duplicates("url_norm").reset_index(drop=True)

    manifest.update({
        "rows_raw_total": n0, "dropped_invalid_for_linkguard": invalid,
        "dropped_label_conflicts": len(conflict_urls),
        "dropped_exact_duplicates": n_before_dedup - len(df),
        "rows_final": len(df),
        "class_counts": {"legit(0)": int((df.label == 0).sum()), "phishing(1)": int((df.label == 1).sum())},
        "by_source": df.groupby(["source", "label"]).size().rename("n").reset_index().to_dict("records"),
        "unique_registered_domains": int(df["domain"].nunique()),
    })
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    with open(os.path.splitext(a.out)[0] + "_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------------- #
# HEURISTIC
# --------------------------------------------------------------------------- #
FLAG_KEYS = [
    ("http", "Uses HTTP"), ("at_sign", "Contains '@'"), ("ip_host", "Hostname is an IP"),
    ("punycode", "Uses punycode"), ("risky_tld", "higher-abuse TLD"),
    ("sens_words_host", "sensitive words in hostname"), ("many_subdomains", "multiple subdomain"),
    ("brand_lookalike", "resembles"),
]


def run_heuristic(urls):
    rows = []
    for u in urls:
        s = lg.inspect_url(u)
        fl = {k: any(pat.lower() in f.lower() for f in s["flags"]) for k, pat in FLAG_KEYS}
        fl["points"], fl["known"], fl["tld"] = s["points"], s["known"], s["tld"]
        fl["flags_text"] = " | ".join(s["flags"])
        rows.append(fl)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# ML BASELINE
# --------------------------------------------------------------------------- #
def strip_for_ml(u, keep_scheme=False):
    u = re.sub(r"^https?://", "", u) if not keep_scheme else u
    return re.sub(r"^www\.", "", u)


def entropy(s):
    if not s:
        return 0.0
    c = Counter(s)
    return -sum(v / len(s) * math.log2(v / len(s)) for v in c.values())


def lexical_features(u, host_only=False):
    p = urlparse(u)
    host = (p.hostname or "")
    path_q = "" if host_only else (p.path or "") + ("?" + p.query if p.query else "")
    s = host + path_q
    labels = host.split(".")
    low = s.lower()
    try:
        import ipaddress
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    return {
        "len_total": len(s), "len_host": len(host), "len_path": len(path_q),
        "n_dots_host": host.count("."), "n_labels": len(labels),
        "n_hyphen_host": host.count("-"), "n_digits_host": sum(c.isdigit() for c in host),
        "digit_ratio": sum(c.isdigit() for c in s) / max(len(s), 1),
        "n_at": s.count("@"), "n_slash": path_q.count("/"), "n_qmark": path_q.count("?"),
        "n_eq": path_q.count("="), "n_amp": path_q.count("&"), "n_pct": s.count("%"),
        "is_ip": is_ip, "punycode": int("xn--" in host),
        "risky_tld": int(labels[-1] in lg.RISKY_TLDS), "tld_len": len(labels[-1]),
        "entropy_host": entropy(host), "entropy_all": entropy(s),
        "sens_words": sum(w in low for w in SUSPICIOUS_WORDS),
        "brand_in_host": int(any(b in host for b in lg.BRANDS)),
        "longest_label": max(len(x) for x in labels) if labels else 0,
    }


def fit_ml(train_urls, y_train, test_urls, host_only, keep_scheme):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    def view(u):
        v = strip_for_ml(u, keep_scheme)
        return v.split("/")[0] if host_only else v

    tr_txt = [view(u) for u in train_urls]
    te_txt = [view(u) for u in test_urls]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                          max_features=300_000, lowercase=True)
    Xtr, Xte = vec.fit_transform(tr_txt), vec.transform(te_txt)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear", random_state=SEED)
    lr.fit(Xtr, y_train)
    p_lr = lr.predict_proba(Xte)[:, 1]

    ftr = pd.DataFrame([lexical_features(u, host_only) for u in train_urls])
    fte = pd.DataFrame([lexical_features(u, host_only) for u in test_urls])
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
    rf.fit(ftr, y_train)
    p_rf = rf.predict_proba(fte)[:, 1]
    imp = pd.Series(rf.feature_importances_, index=ftr.columns).sort_values(ascending=False)
    return {"tfidf_lr": p_lr, "lexical_rf": p_rf}, imp


# --------------------------------------------------------------------------- #
# METRICS
# --------------------------------------------------------------------------- #
def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    return tp, fp, fn, tn


def rates(y, pred):
    tp, fp, fn, tn = confusion(y, pred)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, fpr=fpr,
                accuracy=(tp + tn) / max(tp + fp + fn + tn, 1),
                balanced_acc=(rec + (1 - fpr)) / 2)


def prevalence_precision(rec, fpr, prev):
    d = rec * prev + fpr * (1 - prev)
    return rec * prev / d if d else float("nan")


def bootstrap_ci(y, pred, n=300, seed=SEED):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    f1s, fprs, recs = [], [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        r = rates(y[i], pred[i])
        f1s.append(r["f1"]); fprs.append(r["fpr"]); recs.append(r["recall"])
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    return {"f1_ci": q(f1s), "fpr_ci": q(fprs), "recall_ci": q(recs)}


def score_metrics(y, score):
    from sklearn.metrics import average_precision_score, roc_auc_score
    return {"roc_auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score))}


def recall_at_fpr(y, score, target_fpr):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.interp(target_fpr, fpr, tpr))


# --------------------------------------------------------------------------- #
# EVALUATE
# --------------------------------------------------------------------------- #
def cmd_evaluate(a):
    from sklearn.model_selection import GroupShuffleSplit

    os.makedirs(a.outdir, exist_ok=True)
    df = pd.read_csv(a.data)
    df["label"] = df["label"].astype(int)

    # Group split by registered domain: no domain appears in both train and test
    gss = GroupShuffleSplit(n_splits=1, test_size=a.test_size, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, df["label"], groups=df["domain"]))
    tr, te = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = tr["label"].values, te["label"].values

    # --- dataset artefact checks (reported, because they can inflate ML scores) ---
    def has_path(u):
        p = urlparse(u)
        return int(len(p.path.strip("/")) > 0 or bool(p.query))
    df["has_path"] = df["url_norm"].map(has_path)
    df["is_https"] = df["url_norm"].str.startswith("https://").astype(int)
    artefacts = df.groupby("label")[["has_path", "is_https"]].mean().rename(index={0: "legit", 1: "phishing"})
    src_mix = df.groupby(["source", "label"]).size().rename("n").reset_index()

    # --- heuristic (no training; evaluated on the SAME test split as the ML models) ---
    H = run_heuristic(te["url_norm"])
    te = pd.concat([te, H], axis=1)
    results = {}
    for name, thr in [("LinkGuard heuristic (>=2: suspicious+)", 2), ("LinkGuard heuristic (>=5: high-risk only)", 5)]:
        pred = (te["points"] >= thr).astype(int).values
        r = rates(y_te, pred); r.update(score_metrics(y_te, te["points"].values)); r.update(bootstrap_ci(y_te, pred))
        results[name] = r
    ref_fpr = results["LinkGuard heuristic (>=2: suspicious+)"]["fpr"]

    # --- ML baselines (two views: full URL vs hostname only) ---
    ml_scores, importances = {}, {}
    for view_name, host_only in [("full URL", False), ("host only", True)]:
        probs, imp = fit_ml(tr["url_norm"], y_tr, te["url_norm"], host_only, a.keep_scheme)
        importances[view_name] = imp
        for mname, p in probs.items():
            key = f"{mname} [{view_name}]"
            ml_scores[key] = p
            pred = (p >= 0.5).astype(int)
            r = rates(y_te, pred); r.update(score_metrics(y_te, p)); r.update(bootstrap_ci(y_te, pred))
            r["recall_at_heuristic_fpr"] = recall_at_fpr(y_te, p, max(ref_fpr, 1e-6))
            results[key] = r
    for k in list(results):
        if k.startswith("LinkGuard"):
            results[k]["recall_at_heuristic_fpr"] = results[k]["recall"]
    for k, r in results.items():
        r["precision_at_prev_1pct"] = prevalence_precision(r["recall"], r["fpr"], 0.01)
        r["precision_at_prev_5pct"] = prevalence_precision(r["recall"], r["fpr"], 0.05)

    # --- error analysis: heuristic @ threshold >= 2 ---
    heur_pred = (te["points"] >= 2).astype(int)
    te["heur_pred"] = heur_pred
    best_ml = max((k for k in ml_scores), key=lambda k: results[k]["f1"])
    te["ml_prob"] = ml_scores[best_ml]
    te["ml_pred"] = (te["ml_prob"] >= 0.5).astype(int)
    fp = te[(te.label == 0) & (te.heur_pred == 1)]
    fn = te[(te.label == 1) & (te.heur_pred == 0)]

    def sample_csv(d, name, n=a.sample):
        s = d.sample(min(n, len(d)), random_state=SEED)[
            ["url_norm", "source", "label", "points", "flags_text", "known", "ml_prob"]].copy()
        s["manual_cause"] = ""      # <- fill in by hand during review
        s["manual_notes"] = ""
        s.to_csv(os.path.join(a.outdir, name), index=False)
        d.to_csv(os.path.join(a.outdir, name.replace(".csv", "_ALL.csv")), index=False)

    sample_csv(fp, "heuristic_false_positives_sample.csv")
    sample_csv(fn, "heuristic_false_negatives_sample.csv")

    flag_cols = [k for k, _ in FLAG_KEYS]
    flag_stats = []
    for k in flag_cols:
        ph, lg_n = int(te.loc[te.label == 1, k].sum()), int(te.loc[te.label == 0, k].sum())
        flag_stats.append({"flag": k, "in_phishing": ph, "in_legit": lg_n,
                           "precision_if_flag_fires": ph / (ph + lg_n) if ph + lg_n else float("nan")})
    flag_stats = pd.DataFrame(flag_stats)

    fn_zero = float((fn["points"] == 0).mean()) if len(fn) else float("nan")
    fn["path_has_sens_word"] = fn["url_norm"].map(
        lambda u: any(w in (urlparse(u).path + "?" + urlparse(u).query).lower() for w in SUSPICIOUS_WORDS))
    fn_pathwords = float(fn["path_has_sens_word"].mean()) if len(fn) else float("nan")
    fp_known = float(fp["known"].mean()) if len(fp) else float("nan")
    fp_tlds = fp["tld"].value_counts().head(10)
    fn_tlds = fn["tld"].value_counts().head(10)
    fp_flagmix = fp[flag_cols].sum().sort_values(ascending=False)

    both_wrong = int(((te.heur_pred != te.label) & (te.ml_pred != te.label)).sum())
    only_heur = int(((te.heur_pred != te.label) & (te.ml_pred == te.label)).sum())
    only_ml = int(((te.heur_pred == te.label) & (te.ml_pred != te.label)).sum())

    # --- plots (optional) ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import precision_recall_curve, roc_curve
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        series = {"LinkGuard points": te["points"].values, **ml_scores}
        for k, s in series.items():
            f, t, _ = roc_curve(y_te, s); ax[0].plot(f, t, label=k)
            p, r_, _ = precision_recall_curve(y_te, s); ax[1].plot(r_, p, label=k)
        for k, thr in [(">=2", 2), (">=5", 5)]:
            rr = rates(y_te, (te["points"] >= thr).astype(int).values)
            ax[0].scatter(rr["fpr"], rr["recall"], marker="x", s=80, c="k"); ax[0].annotate(k, (rr["fpr"], rr["recall"]))
        ax[0].set(xlabel="False-positive rate", ylabel="Recall (TPR)", title="ROC"); ax[0].legend(fontsize=7)
        ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
        plt.tight_layout(); plt.savefig(os.path.join(a.outdir, "roc_pr.png"), dpi=150); plt.close()
    except Exception as e:  # matplotlib missing
        print("plot skipped:", e)

    # --- write machine-readable results ---
    summary = {"n_train": len(tr), "n_test": len(te), "test_pos": int(y_te.sum()), "test_neg": int((1 - y_te).sum()),
               "results": results, "best_ml_for_error_overlap": best_ml,
               "error_overlap": {"both_wrong": both_wrong, "only_heuristic_wrong": only_heur, "only_ml_wrong": only_ml}}
    with open(os.path.join(a.outdir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    flag_stats.to_csv(os.path.join(a.outdir, "flag_stats.csv"), index=False)

    # --- Markdown report ---
    manifest_path = os.path.splitext(a.data)[0] + "_manifest.json"
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    write_report(a, summary, results, manifest, artefacts, src_mix, flag_stats, fp, fn, fn_zero, fn_pathwords,
                 fp_known, fp_tlds, fn_tlds, fp_flagmix, importances, best_ml)
    print(f"Done. See {os.path.join(a.outdir, 'REPORT.md')}")


def fmt(x, pct=False):
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.3f}"


def write_report(a, S, R, manifest, artefacts, src_mix, flag_stats, fp, fn, fn_zero, fn_pathwords,
                 fp_known, fp_tlds, fn_tlds, fp_flagmix, importances, best_ml):
    L = []
    w = L.append
    w("# LinkGuard v5 — Heuristic vs ML Baseline: Methodology, Results, Limitations\n")
    w(f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by linkguard_eval.py (seed {SEED})._\n")

    w("## 1. Methodology\n")
    w("### 1.1 Data (real, public; nothing synthetic)\n")
    if manifest:
        w("| Source file | SHA-256 (first 12) | Rows read |\n|---|---|---|")
        for i in manifest.get("inputs", []):
            w(f"| {i['name']} (`{i['file']}`) | {i['sha256'][:12]} | {i['rows_raw']:,} |")
        w(f"\nCleaning: dropped {manifest.get('dropped_invalid_for_linkguard', 0):,} URLs LinkGuard's own "
          f"`normalize_url` rejects, {manifest.get('dropped_label_conflicts', 0):,} URLs carrying both labels, and "
          f"{manifest.get('dropped_exact_duplicates', 0):,} exact duplicates. Final: **{manifest.get('rows_final', 0):,} URLs** "
          f"({manifest.get('class_counts', {})}), {manifest.get('unique_registered_domains', 0):,} registered domains.\n")
    w("Label convention: 1 = phishing (positive), 0 = legitimate.\n")
    w("Source × label counts:\n")
    w(src_mix.to_markdown(index=False) + "\n")

    w("### 1.2 Split\n")
    w(f"Group-shuffle split by registered domain (LinkGuard's `registered_domain`), {int((1-a.test_size)*100)}/"
      f"{int(a.test_size*100)}: no domain appears in both train and test. Train n={S['n_train']:,}; "
      f"test n={S['n_test']:,} ({S['test_pos']:,} phishing / {S['test_neg']:,} legitimate). "
      "The heuristic has no trained parameters, so it is scored on the same test set as the ML models.\n")

    w("### 1.3 Systems compared\n")
    w("* **LinkGuard heuristic** — the unchanged `inspect_url` point score from `linkguard_core.py`. "
      "Two operating points taken from `assess()`: points ≥ 2 (\"suspicious\" or worse ⇒ flagged) and points ≥ 5 (\"high-risk\" only). "
      "**Network/reputation layers (DNS, HTTP reachability, OpenPhish, Safe Browsing, VirusTotal) are excluded**: "
      "feed look-ups would trivially match phishing URLs that came from the same feed (label leakage), and reachability of "
      "archived URLs is meaningless. This evaluates only the URL-signal component.")
    w("* **ML baselines** (deliberately simple): (a) TF-IDF character 3–5-grams + class-balanced logistic regression; "
      "(b) 23 hand-crafted lexical features + class-balanced random forest (300 trees). Each is run on the *full URL* and on the "
      "*hostname only* — the latter is the fair comparison, because the heuristic only inspects the host (plus `@` anywhere in the URL). "
      f"Scheme {'kept' if a.keep_scheme else 'and leading `www.` stripped'} before ML so the model cannot just learn http-vs-https.\n")

    w("### 1.4 Metrics\n")
    w("Precision, recall, F1, false-positive rate (FPR), balanced accuracy, ROC-AUC, PR-AUC; 95 % bootstrap CIs (300 resamples) "
      "for recall, FPR and F1. Because test sets are roughly balanced but real traffic is overwhelmingly legitimate, "
      "**prevalence-adjusted precision** at 1 % and 5 % phishing is also reported "
      "(`recall·π / (recall·π + FPR·(1−π))`). `recall @ heuristic FPR` gives each ML model the same false-alarm budget as the heuristic.\n")

    w("## 2. Results\n")
    w("### 2.1 Main table (test split)\n")
    w("| System | Precision | Recall | F1 | FPR | Bal.Acc | ROC-AUC | PR-AUC | Recall @ heur. FPR | Prec @1% prev | Prec @5% prev |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in R.items():
        w(f"| {k} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['fpr'])} | {fmt(r['balanced_acc'])} | "
          f"{fmt(r['roc_auc'])} | {fmt(r['pr_auc'])} | {fmt(r['recall_at_heuristic_fpr'])} | "
          f"{fmt(r['precision_at_prev_1pct'])} | {fmt(r['precision_at_prev_5pct'])} |")
    w("\n95 % bootstrap CIs:\n")
    w("| System | Recall CI | FPR CI | F1 CI |\n|---|---|---|---|")
    for k, r in R.items():
        c = lambda t: f"[{t[0]:.3f}, {t[1]:.3f}]"
        w(f"| {k} | {c(r['recall_ci'])} | {c(r['fpr_ci'])} | {c(r['f1_ci'])} |")
    w("\nConfusion counts (TP / FP / FN / TN):\n")
    w("| System | TP | FP | FN | TN |\n|---|---|---|---|---|")
    for k, r in R.items():
        w(f"| {k} | {r['tp']:,} | {r['fp']:,} | {r['fn']:,} | {r['tn']:,} |")
    w("\n![ROC and PR](roc_pr.png)\n")

    w("### 2.2 Dataset-artefact check (read before trusting any ML number)\n")
    w("Share of URLs that have a non-empty path/query, and that use HTTPS, per class:\n")
    w(artefacts.round(3).to_markdown() + "\n")
    w("If legitimate URLs are mostly bare domains while phishing URLs carry long paths, the *full URL* ML models can score highly "
      "by detecting \"has a path\" rather than anything about phishing. Compare the *full URL* and *host only* rows: a large drop "
      "for host-only indicates this artefact. Tranco-style legitimate samples are homepages by construction.\n")

    w("## 3. Error analysis — LinkGuard heuristic at points ≥ 2\n")
    w(f"False positives (legit flagged): **{len(fp):,}**. False negatives (phishing missed): **{len(fn):,}**.\n")
    w("### 3.1 Which signals fire? (test split)\n")
    w(flag_stats.round(3).to_markdown(index=False) + "\n")
    w("`precision_if_flag_fires` is the share of URLs with that signal that are truly phishing — a low value marks a noisy rule.\n")
    w("### 3.2 False positives\n")
    w(f"* {fmt(fp_known, True)} of false positives are in LinkGuard's built-in known-domain list "
      "(these still score points on other rules, because the known list does not suppress points).")
    w("* Signals responsible (count of FPs firing each rule):\n")
    w(fp_flagmix.to_frame("count").to_markdown() + "\n")
    w("* Most common TLDs among FPs:\n")
    w(fp_tlds.to_frame("count").to_markdown() + "\n")
    w("### 3.3 False negatives\n")
    w(f"* {fmt(fn_zero, True)} of missed phishing URLs scored **0 points** (no rule fired at all).")
    w(f"* {fmt(fn_pathwords, True)} of missed phishing URLs contain a sensitive word (login, verify, …) in the **path/query**, "
      "which `inspect_url` never inspects (it checks the hostname only).")
    w("* Most common TLDs among FNs:\n")
    w(fn_tlds.to_frame("count").to_markdown() + "\n")
    w("### 3.4 Heuristic vs best ML model\n")
    e = S["error_overlap"]
    w(f"Best ML (by F1): **{best_ml}**. Of test URLs: both wrong = {e['both_wrong']:,}; only the heuristic wrong = "
      f"{e['only_heuristic_wrong']:,}; only ML wrong = {e['only_ml_wrong']:,}.\n")
    w("Random-forest feature importances (top 8, per view):\n")
    for view, imp in importances.items():
        w(f"*{view}*: " + ", ".join(f"{k} ({v:.2f})" for k, v in imp.head(8).items()) + "\n")
    w("### 3.5 Manual review (to complete)\n")
    w("`heuristic_false_positives_sample.csv` and `heuristic_false_negatives_sample.csv` each contain a random sample with empty "
      "`manual_cause` / `manual_notes` columns. Review each URL by hand and label a cause such as: *label noise*, "
      "*legit site with login/secure keyword*, *free-hosting/shortener abuse*, *compromised legitimate site*, *path-only signal*, "
      "*brand typosquat not caught by 0.92 threshold*, *dataset artefact*. Tabulate these counts here:\n")
    w("| Cause | FP count | FN count |\n|---|---|---|\n| _fill in_ | | |\n")

    w("## 4. Limitations\n")
    for t in [
        "**Labels are noisy.** Phishing feeds label by report/crawl time; some URLs are dead, parked or taken down, and a few "
        "\"legitimate\" URLs may be mislabelled. Treat metrics as relative, not absolute.",
        "**Source bias / artefacts.** PhiUSIIL and Tranco legitimate URLs are largely popular homepages; phishing URLs come from "
        "feeds, with different path/length/TLD distributions. Models can separate sources rather than intent. See §2.2.",
        "**Popularity ≠ legitimacy and obscure ≠ malicious.** Real users also visit long-tail legitimate sites that look "
        "unlike a top-N list; this test set underrepresents them, so FPR is probably optimistic.",
        "**Class balance.** Datasets are far more phishing-rich than real traffic. Use the prevalence-adjusted precision columns.",
        "**Temporal drift.** Split is by domain, not by time. Phishing tactics change; a model trained on one snapshot will degrade. "
        "A time-ordered split is recommended if timestamps are available.",
        "**Heuristic scope.** Only the URL-signal layer is evaluated; DNS, reachability, OpenPhish, Google Safe Browsing and "
        "VirusTotal are excluded by design, so this is NOT an evaluation of the full product. In production the reputation "
        "layers would catch many URLs this heuristic misses (and would be leaky to evaluate on feed-derived data).",
        "**`registered_domain` is approximate** (small multi-suffix list, not the Public Suffix List), so group-splitting can leak "
        "across some ccTLD domains and the domain-level counts are slightly off.",
        "**ML baselines are intentionally simple**, untuned, single split, single seed. They indicate a lower bound for what "
        "learned URL models achieve, not state of the art.",
        "**Known-domain list overlap.** Some Tranco/PhiUSIIL legitimate domains are in LinkGuard's own `KNOWN_DOMAINS` list, "
        "which is a point-neutral flag here but may mean legitimate-set results are slightly flattering.",
        "**Defensive/ethics note.** URLs are treated only as strings; nothing was visited.",
    ]:
        w(f"* {t}")
    w("\n## 5. Reproducibility\n")
    w("Files: `linkguard_core.py` (verbatim heuristic), `linkguard_eval.py`, `data/dataset.csv` + manifest with SHA-256 of "
      "each source file, `results/results.json`, `results/flag_stats.csv`, FP/FN CSVs. Run with the same seed (42).")
    with open(os.path.join(a.outdir, "REPORT.md"), "w") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--phiusiil"); p.add_argument("--tranco"); p.add_argument("--openphish")
    p.add_argument("--phishtank"); p.add_argument("--n-legit", type=int, default=50000)
    p.add_argument("--out", default="data/dataset.csv")
    e = sub.add_parser("evaluate")
    e.add_argument("--data", default="data/dataset.csv"); e.add_argument("--outdir", default="results")
    e.add_argument("--test-size", type=float, default=0.3); e.add_argument("--sample", type=int, default=50)
    e.add_argument("--keep-scheme", action="store_true")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
```[cite: 3]

### Summary of What Was Updated vs. Kept
* **Kept unchanged:** `linkguard_core.py` and `linkguard_eval.py`[cite: 1, 3].
* **Added / updated for the hybrid prototype:** `linkguard_ml.py` (new ML feature extraction and scorer) and `linkguard.py` (updated Streamlit app with ML scoring and the `fuse_decision` layer).

Would you like to check how these four files fit together in your repo folder before pushing?
