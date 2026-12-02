"""
MODULE 2 - Feature Extraction (live URL features)
=================================================
Re-implements the URL-based ("lexical / URL-related") and host-based features of the
Hannousse & Yahiouche (2021) dataset so that a URL typed by a user can be turned into exactly the same
feature representation that the dataset (and therefore the trained model) uses.

  * lexical / URL-related : computed from the URL string only (no network, no page visit)
  * host-based            : WHOIS (registration, age, expiry) and DNS lookups (needs internet; if a lookup
                            fails, the same "unknown" codes used in the dataset are returned)

Each definition was calibrated against the 11,430 URLs of the dataset (scripts/validate_extractor.py
reports the per-feature agreement).
"""
from __future__ import annotations

import math
import re
import socket
from datetime import datetime, timezone
from urllib.parse import urlsplit

import tldextract

_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())        # offline public-suffix list (bundled snapshot)

HINTS = ["wp", "login", "includes", "admin", "content", "site", "images", "js", "alibaba", "css", "myaccount",
         "dropbox", "themes", "plugins", "signin", "view"]
SUSPICIOUS_TLDS = {"fit", "tk", "gp", "ga", "work", "ml", "date", "wang", "men", "icu", "online", "click", "country",
                   "stream", "download", "xin", "racing", "jetzt", "ren", "mom", "party", "review", "trade",
                   "accountants", "science", "ninja", "xyz", "faith", "zip", "cricket", "win", "accountant",
                   "realtor", "top", "christmas", "gdn", "link", "asia", "club", "la", "ae", "exposed", "pe", "go.id",
                   "rs", "k12.pa.us", "or.kr", "ce.ke", "audio", "gob.pe", "gov.az", "website", "bj", "mx", "media",
                   "sa.gov.au"}
SHORTENERS = re.compile(
    r"bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl|tr\.im|is\.gd|cli\.gs|yfrog\.com|migre\.me|"
    r"ff\.im|tiny\.cc|url4\.eu|twit\.ac|su\.pr|twurl\.nl|snipurl\.com|short\.to|budurl\.com|ping\.fm|post\.ly|"
    r"just\.as|bkite\.com|snipr\.com|fic\.kr|loopt\.us|doiop\.com|short\.ie|kl\.am|wp\.me|rubyurl\.com|om\.ly|"
    r"to\.ly|bit\.do|lnkd\.in|db\.tt|qr\.ae|adf\.ly|bitly\.com|cur\.lv|ity\.im|q\.gs|po\.st|bc\.vc|twitthis\.com|"
    r"u\.to|j\.mp|buzurl\.com|cutt\.us|u\.bb|yourls\.org|prettylinkpro\.com|scrnch\.me|filoops\.info|vzturl\.com|"
    r"qr\.net|1url\.com|tweez\.me|v\.gd|link\.zip\.net")
STAT_URLS = re.compile(r"at\.ua|usa\.cc|baltazarpresentes\.com\.br|pe\.hu|esy\.es|hol\.es|sweddy\.com|myjino\.ru|96\.lt|ow\.ly")
STAT_IPS = re.compile(
    r"146\.112\.61\.108|213\.174\.157\.151|121\.50\.168\.88|192\.185\.217\.116|78\.46\.211\.158|181\.174\.165\.13|"
    r"46\.242\.145\.103|121\.50\.168\.40|83\.125\.22\.219|46\.242\.145\.98|107\.151\.148\.44|107\.151\.148\.107|"
    r"64\.70\.19\.203|199\.184\.144\.27|107\.151\.148\.108|107\.151\.148\.109|119\.28\.52\.61|54\.83\.43\.69|"
    r"52\.69\.166\.231|216\.58\.192\.225|118\.184\.25\.86|67\.208\.74\.71|23\.253\.126\.58|104\.239\.157\.210|"
    r"175\.126\.123\.219|141\.8\.224\.221|10\.10\.10\.10|43\.229\.108\.32|103\.232\.215\.140|69\.172\.201\.153|"
    r"216\.218\.185\.162|54\.225\.104\.146|103\.243\.24\.98|199\.59\.243\.120|31\.170\.160\.61|213\.19\.128\.77|"
    r"62\.113\.226\.131|208\.100\.26\.234|195\.16\.127\.102|195\.16\.127\.157|34\.196\.13\.28|103\.224\.212\.222|"
    r"172\.217\.4\.225|54\.72\.9\.51|192\.64\.147\.141|198\.200\.56\.183|23\.253\.164\.103|52\.48\.191\.26|"
    r"52\.214\.197\.72|87\.98\.255\.18|209\.99\.17\.27|216\.38\.62\.18|104\.130\.124\.96|47\.89\.58\.141|"
    r"78\.46\.211\.158|54\.86\.225\.156|54\.82\.156\.19|37\.157\.192\.102|204\.11\.56\.48|110\.34\.231\.42")
# same pattern as the dataset authors: dotted IPv4 (+ "/"), hexadecimal IPv4, IPv6, or 7 hex characters in a row
IP_PATTERN = re.compile(
    r"(([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\.([01]?\d\d?|2[0-4]\d|25[0-5])\."
    r"([01]?\d\d?|2[0-4]\d|25[0-5])\/)|((0x[0-9a-fA-F]{1,2})\.(0x[0-9a-fA-F]{1,2})\.(0x[0-9a-fA-F]{1,2})\."
    r"(0x[0-9a-fA-F]{1,2})\/)|(?:[a-fA-F0-9]{1,4}:){7}[a-fA-F0-9]{1,4}|[0-9a-fA-F]{7}")
SPLIT = re.compile(r"[-./?=@&%:_]")

URL_FEATURES = [
    "length_url", "length_hostname", "ip", "nb_dots", "nb_hyphens", "nb_at", "nb_qm", "nb_and", "nb_or", "nb_eq",
    "nb_underscore", "nb_tilde", "nb_percent", "nb_slash", "nb_star", "nb_colon", "nb_comma", "nb_semicolumn",
    "nb_dollar", "nb_space", "nb_www", "nb_com", "nb_dslash", "http_in_path", "https_token", "ratio_digits_url",
    "ratio_digits_host", "punycode", "port", "tld_in_path", "tld_in_subdomain", "abnormal_subdomain",
    "nb_subdomains", "prefix_suffix", "random_domain", "shortening_service", "path_extension",
    "length_words_raw", "char_repeat", "shortest_words_raw", "shortest_word_host", "shortest_word_path",
    "longest_words_raw", "longest_word_host", "longest_word_path", "avg_words_raw", "avg_word_host",
    "avg_word_path", "phish_hints", "domain_in_brand", "brand_in_subdomain", "brand_in_path", "suspecious_tld"]
HOST_FEATURES = ["statistical_report", "whois_registered_domain", "domain_registration_length", "domain_age", "dns_record"]
LIVE_FEATURES = URL_FEATURES + HOST_FEATURES

BRANDS: set[str] = set()          # filled by load_brands() from data/brands.txt (derived from the dataset)


def load_brands(path) -> None:
    try:
        with open(path, encoding="utf-8") as fh:
            BRANDS.update(w.strip().lower() for w in fh if w.strip())
    except OSError:
        pass


# ------------------------------------------------------------------------------------------------ helpers
def _parts(url: str):
    s = urlsplit(url if "://" in url else "http://" + url)
    host = (s.hostname or "").lower()
    ext = _EXTRACT(url)
    path = url.split(s.netloc, 1)[1] if s.netloc and s.netloc in url else s.path
    return s, host, ext, path


def _words(text: str) -> list[str]:
    return [w for w in SPLIT.split(text.lower()) if w]


def _char_repeat(words: list[str]) -> int:
    total = 0
    for w in words:
        for k in (2, 3, 4, 5):
            for i in range(len(w) - k + 1):
                if len(set(w[i:i + k])) == 1:
                    total += 1
    return total


def _stats(words: list[str]):
    if not words:
        return 0, 0, 0.0
    lens = [len(w) for w in words]
    return min(lens), max(lens), sum(lens) / len(lens)


_VOWELS = set("aeiou")


def random_domain_score(domain: str) -> float:
    """Heuristic 'looks random' score for the registered domain (character entropy, digit share and
    consonant runs), replacing the external 'nostril' nonsense detector used by the dataset authors."""
    d = re.sub(r"[^a-z0-9]", "", domain.lower())
    if len(d) < 5:
        return 0.0
    probs = [d.count(c) / len(d) for c in set(d)]
    ent = -sum(p * math.log2(p) for p in probs)
    digits = sum(c.isdigit() for c in d) / len(d)
    runs = max((len(m) for m in re.findall(r"[^aeiou0-9]+", d)), default=0)
    vowel_share = sum(c in _VOWELS for c in d) / len(d)
    return 0.35 * (ent / math.log2(max(len(set(d)), 2))) + 0.3 * digits + 0.15 * min(runs / 5, 1) + 0.2 * (vowel_share < 0.2)


_RANDOM_MODEL = None


def load_random_model(path) -> None:
    """Character n-gram model that reproduces the dataset's random-domain labels (scripts/build_assets.py)."""
    global _RANDOM_MODEL
    try:
        import joblib
        _RANDOM_MODEL = joblib.load(path)
    except Exception:                                   # noqa: BLE001 - fall back to the heuristic
        _RANDOM_MODEL = None


def random_domain(domain: str) -> int:
    if _RANDOM_MODEL is not None:
        return int(_RANDOM_MODEL.predict([domain.lower()])[0])
    return int(random_domain_score(domain) > 0.62)


# ------------------------------------------------------------------------------------------------ URL features
def url_features(url: str) -> dict:
    url = url.strip()
    s, host, ext, path = _parts(url)
    sub, dom, suf = ext.subdomain.lower(), ext.domain.lower(), ext.suffix.lower()
    w_dom, w_sub, w_path = _words(dom), _words(sub), _words(path)
    if not suf and re.fullmatch(r"[\d.]+", dom):        # IP-address host: the dataset counts its octets twice
        w_sub = list(w_dom)
    raw, w_host = w_dom + w_path + w_sub, w_dom + w_sub
    sr, lr, ar = _stats(raw)
    sh, lh, ah = _stats(w_host)
    sp, lp, ap = _stats(w_path)
    low = url.lower()
    f = {
        "length_url": len(url), "length_hostname": len(host),
        "ip": int(bool(IP_PATTERN.search(url))),
        "nb_dots": url.count("."), "nb_hyphens": url.count("-"), "nb_at": url.count("@"), "nb_qm": url.count("?"),
        "nb_and": url.count("&"), "nb_or": url.count("|"), "nb_eq": url.count("="), "nb_underscore": url.count("_"),
        "nb_tilde": int("~" in url), "nb_percent": url.count("%"), "nb_slash": url.count("/"),
        "nb_star": int("*" in url), "nb_colon": url.count(":"), "nb_comma": url.count(","),
        "nb_semicolumn": url.count(";"), "nb_dollar": url.count("$"),
        "nb_space": url.count(" ") + url.count("%20"),
        "nb_www": sum("www" in w for w in raw), "nb_com": sum("com" in w for w in raw),
        "nb_dslash": int(url.rfind("//") > 6),
        "http_in_path": path.lower().count("http"),
        "https_token": int(s.scheme != "https"),
        "ratio_digits_url": sum(c.isdigit() for c in url) / len(url) if url else 0.0,
        "ratio_digits_host": sum(c.isdigit() for c in host) / len(host) if host else 0.0,
        "punycode": int("xn--" in low), "port": int(bool(re.search(r"^[a-z][a-z0-9+\-.]*://[^/]*:\d+", low))),
        "tld_in_path": int(suf in path.lower()),
        "tld_in_subdomain": int(suf in sub),
        "abnormal_subdomain": int(bool(re.search(r"(http[s]?://(w[w]?|\d))([w]?(\d|-))", low))),
        "nb_subdomains": min(max(url.count("."), 1), 3),
        "prefix_suffix": int(bool(re.findall(r"https?://[^\-]+-[^\-]+/", low))),
        "random_domain": random_domain(dom),
        "shortening_service": int(bool(SHORTENERS.search(low))),
        "path_extension": int(bool(re.search(r"\.(txt|exe|js)$", s.path.lower()))),
        "length_words_raw": len(raw), "char_repeat": _char_repeat(raw),
        "shortest_words_raw": sr, "shortest_word_host": sh, "shortest_word_path": sp,
        "longest_words_raw": lr, "longest_word_host": lh, "longest_word_path": lp,
        "avg_words_raw": ar, "avg_word_host": ah, "avg_word_path": ap,
        "phish_hints": sum(low.count(h) for h in HINTS),
        "domain_in_brand": int(dom in BRANDS),
        "brand_in_subdomain": int(any(f".{b}." in f".{sub}." and b not in dom for b in BRANDS)),
        "brand_in_path": int(any(f".{b}." in path.lower() and b not in dom for b in BRANDS)),
        "suspecious_tld": int(suf in SUSPICIOUS_TLDS),
    }
    return f


# ------------------------------------------------------------------------------------------------ host features
def host_features(url: str, timeout: float = 4.0, online: bool = True) -> tuple[dict, dict]:
    """WHOIS / DNS based features. Returns (features, info). When offline or a lookup fails, the dataset's
    own 'unknown' codes are used (statistical_report=2, domain_age=-1, registration_length=0, dns_record=1)."""
    _, host, ext, _ = _parts(url)
    reg = ".".join(p for p in (ext.domain, ext.suffix) if p).lower()
    info = {"registered_domain": reg, "whois": "not queried", "dns": "not queried", "ip_address": None}
    f = {"statistical_report": 2, "whois_registered_domain": 1, "domain_registration_length": 0,
         "domain_age": -1, "dns_record": 1}
    if STAT_URLS.search(url.lower()):
        f["statistical_report"] = 1
    if not online or not reg:
        return f, info
    socket.setdefaulttimeout(timeout)
    try:                                                     # DNS / IP reputation
        ip = socket.gethostbyname(host or reg)
        info["ip_address"] = ip
        if f["statistical_report"] != 1:
            f["statistical_report"] = 1 if STAT_IPS.search(ip) else 0
    except OSError:
        info["dns"] = "host does not resolve"
    try:
        import dns.resolver
        dns.resolver.resolve(reg, "NS", lifetime=timeout)
        f["dns_record"] = 0
        info["dns"] = "NS record found"
    except Exception as exc:                                  # noqa: BLE001
        info["dns"] = f"no NS record ({type(exc).__name__})"
    try:                                                     # WHOIS
        import whois
        w = whois.whois(reg)
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        def first(v):
            return v[0] if isinstance(v, list) else v
        created, expires, name = first(w.creation_date), first(w.expiration_date), first(w.domain_name)
        if name and reg.split(".")[0] in str(name).lower():
            f["whois_registered_domain"] = 0
        if isinstance(created, datetime):
            f["domain_age"] = max((now - created.replace(tzinfo=None)).days, 0)
        if isinstance(expires, datetime):
            f["domain_registration_length"] = max((expires.replace(tzinfo=None) - now).days, 0)
        info["whois"] = f"created {created:%Y-%m-%d}" if isinstance(created, datetime) else "no creation date"
    except Exception as exc:                                  # noqa: BLE001
        info["whois"] = f"lookup failed ({type(exc).__name__})"
    return f, info


def extract_live(url: str, online: bool = True) -> tuple[dict, dict]:
    hf, info = host_features(url, online=online)
    return {**url_features(url), **hf}, info
