"""
LinkGuard v5 - URL and website risk checker
Install: pip install streamlit requests pandas
Run:     streamlit run linkguard.py

Optional API keys (environment variables or .streamlit/secrets.toml):
GOOGLE_SAFE_BROWSING_API_KEY
VIRUSTOTAL_API_KEY

Note: Reachability is not proof of legitimacy; no threat-feed match is
not proof of safety. This is a screening tool, not a guarantee.
"""
import os
import re
import socket
import ipaddress
import difflib
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse, urljoin, quote

import requests
import streamlit as st

APP_TITLE = "LinkGuard"
USER_AGENT = "LinkGuard/5.0"
TIMEOUT = 8
MAX_REDIRECTS = 5
OPENPHISH_URL = "https://openphish.com/feed.txt"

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

st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")


def secret(name):
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return value or os.getenv(name, "")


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
            return {"reachable": False, "status": None, "final_url": current,
                    "redirects": history, "ips": ips, "error": error}
        try:
            response = session.get(current, headers=headers, timeout=TIMEOUT,
                                   allow_redirects=False, stream=True)
            status = response.status_code
            location = response.headers.get("Location")
            response.close()
        except requests.RequestException as exc:
            return {"reachable": False, "status": None, "final_url": current,
                    "redirects": history, "ips": ips,
                    "error": f"Connection failed: {type(exc).__name__}"}
        if status in (301, 302, 303, 307, 308) and location:
            if hop >= MAX_REDIRECTS:
                return {"reachable": True, "status": status, "final_url": current,
                        "redirects": history, "ips": ips,
                        "error": "Maximum redirect limit reached."}
            try:
                next_url = normalize_url(urljoin(current, location))
            except ValueError:
                return {"reachable": True, "status": status, "final_url": current,
                        "redirects": history, "ips": ips,
                        "error": "Redirect target was invalid or unsupported."}
            history.append({"from": current, "to": next_url, "status": status})
            current = next_url
            continue
        return {"reachable": True, "status": status, "final_url": current,
                "redirects": history, "ips": ips, "error": None}
    return {"reachable": False, "status": None, "final_url": current,
            "redirects": history, "ips": [], "error": "Could not complete check."}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openphish():
    try:
        response = requests.get(OPENPHISH_URL, headers={"User-Agent": USER_AGENT},
                                timeout=12)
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
    endpoint = ("https://safebrowsing.googleapis.com/v4/threatMatches:find"
                f"?key={quote(api_key)}")
    payload = {
        "client": {"clientId": "linkguard-app", "clientVersion": "5.0"},
        "threatInfo": {
            "threatTypes": ["MALWARE", "SOCIAL_ENGINEERING",
                            "UNWANTED_SOFTWARE",
                            "POTENTIALLY_HARMFUL_APPLICATION"],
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
            headers={"x-apikey": api_key}, data={"url": url}, timeout=12)
        if submitted.status_code not in (200, 201):
            return f"API error ({submitted.status_code})"
        analysis_id = submitted.json().get("data", {}).get("id")
        if not analysis_id:
            return "No analysis ID returned"
        report = requests.get(
            f"https://www.virustotal.com/api/v3/analyses/{analysis_id}",
            headers={"x-apikey": api_key}, timeout=12)
        if report.status_code != 200:
            return "Analysis pending"
        stats = report.json().get("data", {}).get("attributes", {}).get("stats", {})
        return (f"{int(stats.get('malicious', 0))} malicious, "
                f"{int(stats.get('suspicious', 0))} suspicious detections")
    except requests.RequestException:
        return "Service unavailable"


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


def scan_url(url):
    signals = inspect_url(url)
    connectivity = check_connectivity(url)
    feed = fetch_openphish()
    reputation = {
        "OpenPhish": "Match found" if openphish_match(url, feed) else "No match found",
        "Google Safe Browsing": google_safe_browsing(
            url, secret("GOOGLE_SAFE_BROWSING_API_KEY")),
        "VirusTotal": virustotal_check(url, secret("VIRUSTOTAL_API_KEY")),
    }
    verdict, level = assess(reputation, signals, connectivity)
    return {
        "url": url, "signals": signals, "connectivity": connectivity,
        "reputation": reputation, "verdict": verdict, "level": level,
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
<h1>🛡️ LinkGuard</h1>
<p>Inspect links before clicking — DNS, connectivity, URL signals and threat reputation.</p>
</div>
""", unsafe_allow_html=True)
st.caption("A reachable website is not necessarily legitimate. A clean reputation result is not a safety guarantee.")

with st.sidebar:
    st.header("Understanding results")
    st.markdown(
        "- **Threat reported:** a configured threat source found a match.\n"
        "- **High risk:** multiple URL warning signals.\n"
        "- **Suspicious:** some signals need manual review.\n"
        "- **Reachable / unverified:** server responds, legitimacy is not proven.\n"
        "- **Unreachable / unknown:** no safety conclusion can be made."
    )
    st.divider()
    st.caption("Google Safe Browsing and VirusTotal need API keys. OpenPhish is checked when its feed is available.")

tab_scan, tab_batch, tab_about = st.tabs(["Scan URL", "Batch Check", "How It Works"])

with tab_scan:
    with st.container(border=True):
        st.subheader("Check a website")
        url_text = st.text_input("Paste website URL", placeholder="https://example.com")
        do_scan = st.button("Analyze URL", type="primary", use_container_width=True)
    if do_scan:
        try:
            normalized = normalize_url(url_text)
            with st.spinner("Checking DNS, website response and threat reputation..."):
                st.session_state["linkguard_result"] = scan_url(normalized)
        except ValueError as exc:
            st.error(str(exc))
    result = st.session_state.get("linkguard_result")
    if result:
        st.divider()
        st.subheader("Assessment")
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
        conn, sig, rep = result["connectivity"], result["signals"], result["reputation"]
        col1, col2, col3 = st.columns(3)
        col1.metric("HTTP reachable", "Yes" if conn["reachable"] else "No")
        col2.metric("HTTP status", str(conn["status"] or "N/A"))
        col3.metric("URL risk points", sig["points"])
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
            "Reachable": conn["reachable"], "HTTP status": conn["status"],
            "Final URL": conn["final_url"], "Redirect count": len(conn["redirects"]),
            "Connection note": conn["error"] or "No connection error",
        })
        if conn["redirects"]:
            st.dataframe(conn["redirects"], use_container_width=True)
        st.markdown("#### URL warning signs")
        if sig["flags"]:
            for flag in sig["flags"]:
                st.write("• " + flag)
        else:
            st.write("No URL-pattern warning signs were detected.")
        report_lines = [
            "LinkGuard Report", f"Checked: {result['checked']}",
            f"URL: {result['url']}", f"Assessment: {result['verdict']}",
            f"Reachable: {conn['reachable']}", f"HTTP status: {conn['status']}",
            f"Final URL: {conn['final_url']}", f"Reputation: {rep}",
            "", "Warnings:", *(["- " + x for x in sig["flags"]] or ["- None"]),
            "", "A reachable site or no reputation match does not guarantee safety.",
        ]
        st.download_button("Download scan report", "\n".join(report_lines),
                           file_name="linkguard_report.txt", mime="text/plain")

with tab_batch:
    st.subheader("Check multiple URLs")
    batch_text = st.text_area("Paste one URL per line",
                              placeholder="https://google.com\nhttps://example.org",
                              height=180)
    if st.button("Run Batch Check", type="primary"):
        lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if not lines:
            st.warning("Paste at least one URL.")
        else:
            rows = []
            progress = st.progress(0)
            for index, raw in enumerate(lines):
                try:
                    normalized = normalize_url(raw)
                    item = scan_url(normalized)
                    rows.append({
                        "URL": normalized, "Assessment": item["verdict"],
                        "Reachable": item["connectivity"]["reachable"],
                        "HTTP": item["connectivity"]["status"],
                        "OpenPhish": item["reputation"]["OpenPhish"],
                        "Risk points": item["signals"]["points"],
                    })
                except ValueError as exc:
                    rows.append({"URL": raw, "Assessment": "Invalid: " + str(exc),
                                 "Reachable": False, "HTTP": None,
                                 "OpenPhish": "Not checked", "Risk points": None})
                progress.progress((index + 1) / len(lines))
            st.dataframe(rows, use_container_width=True)
            import pandas as pd
            csv_content = pd.DataFrame(rows).to_csv(index=False)
            st.download_button("Download CSV", csv_content,
                               file_name="linkguard_batch_results.csv",
                               mime="text/csv")

with tab_about:
    st.subheader("How LinkGuard works")
    st.markdown("""
1. **URL validation:** accepts HTTP/HTTPS and normalizes URLs without a scheme.
2. **DNS verification:** resolves the host and refuses non-public IP destinations.
3. **Connectivity:** requests the website and checks its HTTP response.
4. **Redirects:** follows redirects manually, checking each destination before requesting it.
5. **Threat reputation:** checks the OpenPhish feed and optional Google Safe Browsing and VirusTotal APIs.
6. **URL signals:** checks suspicious words, risky TLDs, punycode, IP-based hosts, subdomains and possible brand lookalikes.
7. **Assessment:** combines evidence without treating HTTPS, reachability or a known-domain entry as proof of safety.

### Limitations
- A website being reachable does not mean it is genuine or safe.
- A new phishing site may not yet appear in reputation feeds.
- Legitimate websites can have suspicious-looking URL features.
- The built-in known-domain list is limited, not a complete allowlist.
- The registered-domain helper handles common suffixes, not the entire Public Suffix List.
- Firewalls, bot protection, regional restrictions and downtime can affect connectivity checks.
- DNS is checked before the HTTP request, but this is not a fully DNS-pinned network proxy.
- For production deployment, use network egress controls and a dedicated scanning service.
""")
