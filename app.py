"""
LinkGuard v6 (Hybrid) - URL and website risk checker combining:
  1. Rule-based heuristic indicators (linkguard_core.py)
  2. Trained ML phishing probability classifier (linkguard_ml.py)
  3. Transparent decision-fusion layer + live threat intelligence

Install: pip install streamlit requests pandas numpy scikit-learn scipy joblib
Run:     streamlit run linkguard.py
"""
import os
import re
import socket
import ipaddress
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse, urljoin, quote

import pandas as pd
import requests
import streamlit as st

import linkguard_core as lg
from linkguard_ml import PhishingMLScorer

APP_TITLE = "LinkGuard"
USER_AGENT = "LinkGuard/6.0-Hybrid"
TIMEOUT = 8
MAX_REDIRECTS = 5
OPENPHISH_URL = "https://openphish.com/feed.txt"

st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner=False)
def get_ml_scorer():
    return PhishingMLScorer()


def secret(name):
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return value or os.getenv(name, "")


def resolve_public_host(host):
    """Resolve hostname and refuse private, loopback, link-local and reserved IPs."""
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            addresses = list({ipaddress.ip_address(record[4][0]) for record in records})
        except socket.gaierror:
            return [], "DNS lookup failed: domain could not be resolved."
        except Exception as exc:
            return [], f"DNS lookup error: {type(exc).__name__}"
    if not addresses:
        return [], "DNS returned no addresses."
    for address in addresses:
        if not address.is_global:
            return [], f"Blocked non-public destination address: {address}"
    return sorted({str(address) for address in addresses}), None


def check_connectivity(start_url):
    """Check each redirect manually and validate every redirect destination."""
    current = start_url
    history = []
    session = requests.Session()
    session.trust_env = False
    headers = {"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    for hop in range(MAX_REDIRECTS + 1):
        host = urlparse(current).hostname or ""
        ips, error = resolve_public_host(host)
        if error:
            return {
                "reachable": False, "status": None, "final_url": current,
                "redirects": history, "ips": ips, "error": error,
            }
        try:
            response = session.get(
                current, headers=headers, timeout=TIMEOUT,
                allow_redirects=False, stream=True,
            )
            status = response.status_code
            location = response.headers.get("Location")
            response.close()
        except requests.RequestException as exc:
            return {
                "reachable": False, "status": None, "final_url": current,
                "redirects": history, "ips": ips,
                "error": f"Connection failed: {type(exc).__name__}",
            }
        if status in (301, 302, 303, 307, 308) and location:
            if hop >= MAX_REDIRECTS:
                return {
                    "reachable": True, "status": status, "final_url": current,
                    "redirects": history, "ips": ips,
                    "error": "Maximum redirect limit reached.",
                }
            try:
                next_url = lg.normalize_url(urljoin(current, location))
            except ValueError:
                return {
                    "reachable": True, "status": status, "final_url": current,
                    "redirects": history, "ips": ips,
                    "error": "Redirect target was invalid or unsupported.",
                }
            history.append({"from": current, "to": next_url, "status": status})
            current = next_url
            continue
        return {
            "reachable": True, "status": status, "final_url": current,
            "redirects": history, "ips": ips, "error": None,
        }
    return {
        "reachable": False, "status": None, "final_url": current,
        "redirects": history, "ips": [], "error": "Could not complete check.",
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openphish():
    try:
        response = requests.get(
            OPENPHISH_URL, headers={"User-Agent": USER_AGENT}, timeout=12
        )
        response.raise_for_status()
        urls, hosts = set(), set()
        for line in response.text.splitlines():
            item = line.strip()
            if item.startswith(("http://", "https://")):
                parsed = urlparse(item)
                if parsed.hostname:
                    urls.add(item.rstrip("/").lower())
                    hosts.add(parsed.hostname.lower())
        return urls, hosts, None
    except requests.RequestException as exc:
        return set(), set(), f"OpenPhish feed unavailable ({type(exc).__name__})."


def openphish_match(url, feed):
    urls, hosts, _ = feed
    host = (urlparse(url).hostname or "").lower()
    return url.rstrip("/").lower() in urls or host in hosts


def google_safe_browsing(url, api_key):
    if not api_key:
        return "Not configured"
    endpoint = (
        "https://safebrowsing.googleapis.com/v4/threatMatches:find"
        f"?key={quote(api_key)}"
    )
    payload = {
        "client": {"clientId": "linkguard-app", "clientVersion": "6.0"},
        "threatInfo": {
            "threatTypes": [
                "MALWARE", "SOCIAL_ENGINEERING",
                "UNWANTED_SOFTWARE", "POTENTIALLY_HARMFUL_APPLICATION",
            ],
            "platformTypes": ["ANY_PLATFORM"],
            "threatEntryTypes": ["URL"],
            "threatEntries": [{"url": url}],
        },
    }
    try:
        response = requests.post(endpoint, json=payload, timeout=10)
        if response.status_code == 200:
            return "Threat found" if response.json().get("matches") else "No threat found"
        return f"API error ({response.status_code})"
    except requests.RequestException:
        return "Service unavailable"


def virustotal_check(url, api_key):
    if not api_key:
        return "Not configured"
    try:
        submitted = requests.post(
            "https://www.virustotal.com/api/v3/urls",
            headers={"x-apikey": api_key}, data={"url": url}, timeout=12,
        )
        if submitted.status_code not in (200, 201):
            return f"API error ({submitted.status_code})"
        analysis_id = submitted.json().get("data", {}).get("id")
        if not analysis_id:
            return "No analysis ID returned"
        report = requests.get(
            f"https://www.virustotal.com/api/v3/analyses/{analysis_id}",
            headers={"x-apikey": api_key}, timeout=12,
        )
        if report.status_code != 200:
            return "Analysis pending"
        stats = report.json().get("data", {}).get("attributes", {}).get("stats", {})
        return (
            f"{int(stats.get('malicious', 0))} malicious, "
            f"{int(stats.get('suspicious', 0))} suspicious detections"
        )
    except requests.RequestException:
        return "Service unavailable"


def _vt_malicious_count(vt_status: str) -> int:
    match = re.search(r"(\d+)\s+malicious", str(vt_status or ""))
    return int(match.group(1)) if match else 0


def fuse_decision(reputation: dict, signals: dict, ml_result: dict, connectivity: dict) -> dict:
    """
    Decision-fusion layer combining:
      1. Threat intelligence feeds (highest priority)
      2. Rule-based URL heuristic signals (linkguard_core.inspect_url)
      3. ML classifier phishing probability (linkguard_ml.PhishingMLScorer)
      4. Reachability & known-domain context
    """
    reasons = []
    points = int(signals.get("points", 0))
    known = bool(signals.get("known", False))
    reachable = bool(connectivity.get("reachable", False))

    ml_avail = bool(ml_result.get("available"))
    ml_prob = ml_result.get("probability")
    med_thr = float(ml_result.get("recommended_med_threshold", 0.50))
    high_thr = float(ml_result.get("recommended_high_threshold", 0.85))

    # 1. Authoritative Threat-Intelligence Overrides
    if reputation.get("OpenPhish") == "Match found":
        reasons.append("Threat Intelligence: Listed as active phishing by OpenPhish.")
        return {
            "verdict": "Phishing URL listed by OpenPhish",
            "level": "error",
            "reasons": reasons,
        }

    if reputation.get("Google Safe Browsing") == "Threat found":
        reasons.append("Threat Intelligence: Flagged by Google Safe Browsing.")
        return {
            "verdict": "Threat reported by Google Safe Browsing",
            "level": "error",
            "reasons": reasons,
        }

    vt_mal = _vt_malicious_count(reputation.get("VirusTotal", ""))
    if vt_mal > 0:
        reasons.append(f"Threat Intelligence: {vt_mal} malicious engine detection(s) on VirusTotal.")
        return {
            "verdict": "Threat detected by VirusTotal",
            "level": "error",
            "reasons": reasons,
        }

    # 2. Rule-Based + ML Evidence Synthesis
    rule_high = points >= 5
    rule_med = points >= 2
    ml_high = ml_avail and ml_prob is not None and ml_prob >= high_thr
    ml_med = ml_avail and ml_prob is not None and ml_prob >= med_thr

    if points > 0:
        reasons.append(
            f"Rule Engine: Triggered {points} risk point(s) across {len(signals.get('flags', []))} indicator(s)."
        )
    else:
        reasons.append("Rule Engine: 0 static URL warning points triggered.")

    if ml_avail and ml_prob is not None:
        reasons.append(
            f"ML Classifier ({ml_result.get('model_name')}): Phishing probability = {ml_prob:.1%} "
            f"(TF-IDF LR: {ml_result.get('p_tfidf_lr', 0):.1%}, Lexical RF: {ml_result.get('p_lexical_rf', 0):.1%})."
        )
    else:
        reasons.append(
            f"ML Classifier: Unavailable ({ml_result.get('error', 'model file missing')}); using rules + feeds."
        )

    # Known-domain dampening when ML flags a bare/known domain without strong rule evidence
    if known and not rule_high and not ml_high:
        reasons.append(
            "Domain Context: Registered domain is in LinkGuard's built-in known-domain list."
        )

    if rule_high or ml_high or (rule_med and ml_med):
        if rule_high and ml_high:
            reasons.append("Fusion Outcome: High-confidence agreement — both rules and ML indicate severe phishing risk.")
        elif rule_med and ml_med and not (rule_high or ml_high):
            reasons.append("Fusion Outcome: Corroborated risk — moderate rule score and elevated ML probability reinforce each other.")
        elif ml_high:
            reasons.append("Fusion Outcome: Escalated by ML classifier exceeding high-precision threshold.")
        else:
            reasons.append("Fusion Outcome: Escalated by high static rule-based risk points.")
        return {
            "verdict": "High-risk URL indicators — investigate before opening",
            "level": "error",
            "reasons": reasons,
        }

    if (rule_med or ml_med) and not (known and points == 0):
        if rule_med and not ml_med and ml_avail:
            reasons.append("Fusion Outcome: Rule engine flagged suspicious URL structure while ML probability stayed low.")
        elif ml_med and not rule_med:
            reasons.append("Fusion Outcome: ML classifier detected lexical/n-gram patterns missed by static rules.")
        return {
            "verdict": "Suspicious URL indicators — verify independently",
            "level": "warning",
            "reasons": reasons,
        }

    # 3. Low Rule & Low ML Signal -> Connectivity & Legitimacy Context
    if not reachable:
        reasons.append("Connectivity: Endpoint did not respond; safety cannot be verified.")
        return {
            "verdict": "Unreachable / unknown — safety cannot be determined",
            "level": "warning",
            "reasons": reasons,
        }

    if known:
        reasons.append("Fusion Outcome: Known domain is reachable with low rule and ML risk signals.")
        return {
            "verdict": "Known domain is reachable — no threat found by configured checks",
            "level": "success",
            "reasons": reasons,
        }

    reasons.append("Fusion Outcome: Low rule points, low ML probability, and no threat-feed match; legitimacy remains unverified.")
    return {
        "verdict": "Reachable — no known threat found; legitimacy remains unverified",
        "level": "info",
        "reasons": reasons,
    }


def scan_url(url):
    signals = lg.inspect_url(url)
    connectivity = check_connectivity(url)
    feed = fetch_openphish()
    reputation = {
        "OpenPhish": "Match found" if openphish_match(url, feed) else "No match found",
        "Google Safe Browsing": google_safe_browsing(
            url, secret("GOOGLE_SAFE_BROWSING_API_KEY")
        ),
        "VirusTotal": virustotal_check(url, secret("VIRUSTOTAL_API_KEY")),
    }
    ml_result = get_ml_scorer().predict_proba(url)
    decision = fuse_decision(reputation, signals, ml_result, connectivity)
    return {
        "url": url,
        "signals": signals,
        "ml": ml_result,
        "connectivity": connectivity,
        "reputation": reputation,
        "verdict": decision["verdict"],
        "level": decision["level"],
        "fusion_reasons": decision["reasons"],
        "feed_error": feed[2],
        "checked": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


# ------------------------------ STREAMLIT UI ------------------------------
st.markdown("""
<style>
.stApp {background:linear-gradient(160deg,#0a0f1e 0%,#111827 55%,#0f172a 100%);}
.hero {padding:2rem;border:1px solid #1e3a5f;border-radius:18px;
background:linear-gradient(135deg,#0c2340,#0f172a 65%,#1a1040);margin-bottom:1rem;}
.hero h1 {color:#f1f5f9;font-size:2.5rem;margin:0;}
.hero p {color:#a8b5c7;margin:.5rem 0 0;}
</style>
<div class="hero">
<h1>🛡️ LinkGuard Hybrid</h1>
<p>Hybrid phishing detection — Rule-based heuristics, trained ML classifier, DNS/connectivity & threat reputation.</p>
</div>
""", unsafe_allow_html=True)

scorer_status = get_ml_scorer()
if scorer_status.loaded:
    st.caption(
        f" ML Model Loaded: {scorer_status.artifact.get('model_name')} "
        f"(Trained on {scorer_status.artifact.get('n_samples', 0):,} PhiUSIIL URLs | "
        f"Holdout ROC-AUC: {scorer_status.artifact.get('holdout_roc_auc', 'N/A')})"
    )
else:
    st.warning(
        f" ML model file not loaded (`{scorer_status.error}`). "
        "Run the training command to generate `models/linkguard_hybrid_ml.joblib`."
    )

with st.sidebar:
    st.header("Hybrid Architecture")
    st.markdown(
        "1. **Rule-Based Layer:** Inspects scheme, IP hosts, `@`, punycode, risky TLDs, keywords, and brand lookalikes.\n"
        "2. **ML Classifier:** Combines character n-gram TF-IDF Logistic Regression and 25-feature Lexical Random Forest.\n"
        "3. **Decision Fusion:** Synthesizes threat feeds, rule points, ML probability, and reachability transparently."
    )
    st.divider()
    st.caption("A reachable site or low risk score is not a guarantee of legitimacy.")

tab_scan, tab_batch, tab_about = st.tabs(["Scan URL", "Batch Check", "How It Works"])

with tab_scan:
    with st.container(border=True):
        st.subheader("Check a website")
        url_text = st.text_input("Paste website URL", placeholder="https://example.com")
        do_scan = st.button("Analyze URL", type="primary", use_container_width=True)

    if do_scan:
        try:
            normalized = lg.normalize_url(url_text)
            with st.spinner("Running rules, ML classifier, DNS/HTTP checks, and threat reputation..."):
                st.session_state["linkguard_result"] = scan_url(normalized)
        except ValueError as exc:
            st.error(str(exc))

    result = st.session_state.get("linkguard_result")
    if result:
        st.divider()
        st.subheader("Hybrid Assessment")
        if result["level"] == "error":
            st.error(result["verdict"])
        elif result["level"] == "warning":
            st.warning(result["verdict"])
        elif result["level"] == "success":
            st.success(result["verdict"])
        else:
            st.info(result["verdict"])

        st.code(result["url"], language=None)
        st.caption("Checked: " + result["checked"])

        conn, sig, rep, ml = (
            result["connectivity"], result["signals"], result["reputation"], result["ml"]
        )
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("HTTP reachable", "Yes" if conn["reachable"] else "No")
        col2.metric("HTTP status", str(conn["status"] or "N/A"))
        col3.metric("Rule risk points", sig["points"])
        col4.metric(
            "ML phishing prob.",
            f"{ml['probability']:.1%}" if ml.get("available") and ml.get("probability") is not None else "N/A",
        )

        st.markdown("#### Decision fusion breakdown")
        for reason in result.get("fusion_reasons", []):
            st.write("• " + reason)

        st.markdown("#### Domain information")
        st.write({
            "Hostname": sig["host"],
            "Approximate registered domain": sig["domain"],
            "Top-level domain": sig["tld"],
            "In built-in known-domain list": sig["known"],
            "Resolved public IPs": conn["ips"],
        })

        st.markdown("#### Threat reputation")
        st.write(rep)
        if result["feed_error"]:
            st.caption(result["feed_error"])

        st.markdown("#### Website connectivity")
        st.write({
            "Reachable": conn["reachable"],
            "HTTP status": conn["status"],
            "Final URL": conn["final_url"],
            "Redirect count": len(conn["redirects"]),
            "Connection note": conn["error"] or "No connection error",
        })
        if conn["redirects"]:
            st.dataframe(conn["redirects"], use_container_width=True)

        st.markdown("#### Rule-based URL warning signs")
        if sig["flags"]:
            for flag in sig["flags"]:
                st.write("• " + flag)
        else:
            st.write("No static URL-pattern warning signs were detected.")

        report_lines = [
            "LinkGuard Hybrid Report",
            f"Checked: {result['checked']}",
            f"URL: {result['url']}",
            f"Assessment: {result['verdict']}",
            f"Rule risk points: {sig['points']}",
            f"ML phishing probability: {ml.get('probability')}",
            f"Reachable: {conn['reachable']} (HTTP {conn['status']})",
            f"Final URL: {conn['final_url']}",
            f"Reputation: {rep}",
            "",
            "Decision Fusion Breakdown:",
            *(["- " + r for r in result.get("fusion_reasons", [])]),
            "",
            "Rule Warnings:",
            *(["- " + x for x in sig["flags"]] or ["- None"]),
        ]
        st.download_button(
            "Download scan report",
            "\n".join(report_lines),
            file_name="linkguard_hybrid_report.txt",
            mime="text/plain",
        )

with tab_batch:
    st.subheader("Check multiple URLs")
    batch_text = st.text_area(
        "Paste one URL per line",
        placeholder="https://google.com\nhttps://example.org",
        height=180,
    )
    if st.button("Run Batch Check", type="primary"):
        lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if not lines:
            st.warning("Paste at least one URL.")
        else:
            rows = []
            progress = st.progress(0)
            for index, raw in enumerate(lines):
                try:
                    normalized = lg.normalize_url(raw)
                    item = scan_url(normalized)
                    ml_p = item["ml"].get("probability")
                    rows.append({
                        "URL": normalized,
                        "Assessment": item["verdict"],
                        "Rule points": item["signals"]["points"],
                        "ML prob": f"{ml_p:.1%}" if ml_p is not None else "N/A",
                        "Reachable": item["connectivity"]["reachable"],
                        "HTTP": item["connectivity"]["status"],
                        "OpenPhish": item["reputation"]["OpenPhish"],
                    })
                except ValueError as exc:
                    rows.append({
                        "URL": raw,
                        "Assessment": "Invalid: " + str(exc),
                        "Rule points": None,
                        "ML prob": None,
                        "Reachable": False,
                        "HTTP": None,
                        "OpenPhish": "Not checked",
                    })
                progress.progress((index + 1) / len(lines))
            st.dataframe(rows, use_container_width=True)
            csv_content = pd.DataFrame(rows).to_csv(index=False)
            st.download_button(
                "Download CSV",
                csv_content,
                file_name="linkguard_batch_results.csv",
                mime="text/csv",
            )

with tab_about:
    st.subheader("How LinkGuard Hybrid works")
    st.markdown("""
1. **URL normalization & DNS verification:** Validates HTTP/HTTPS URLs and blocks non-public IP destinations.
2. **Rule-based detection (`linkguard_core.py`):** Evaluates transparent static indicators (HTTP vs HTTPS, `@`, IP hostnames, punycode, risky TLDs, sensitive keywords, subdomain depth, and brand lookalikes).
3. **Machine-learning classifier (`linkguard_ml.py`):** Estimates phishing probability using a hybrid ensemble (character 3–5-gram TF-IDF Logistic Regression + 25-feature Lexical Random Forest) trained on the UCI PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024).
4. **Decision-fusion layer (`fuse_decision`):** Prioritizes confirmed threat-feed matches, synthesizes rule points and ML probabilities, accounts for known-domain context and reachability, and prints an auditable explanation for every verdict.
""")
