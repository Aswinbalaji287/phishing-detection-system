"""Human-readable descriptions of the 87 dataset features (used by SHAP explanations and the UI)."""

INFO = {
    # ---------------- URL-based (lexical / URL-related)
    "length_url": ("URL", "Length of the full URL"), "length_hostname": ("URL", "Length of the host name"),
    "ip": ("URL", "IP address or long hex string used in the URL"), "nb_dots": ("URL", "Number of '.'"),
    "nb_hyphens": ("URL", "Number of '-'"), "nb_at": ("URL", "Number of '@'"), "nb_qm": ("URL", "Number of '?'"),
    "nb_and": ("URL", "Number of '&'"), "nb_or": ("URL", "Number of '|'"), "nb_eq": ("URL", "Number of '='"),
    "nb_underscore": ("URL", "Number of '_'"), "nb_tilde": ("URL", "Contains '~'"), "nb_percent": ("URL", "Number of '%'"),
    "nb_slash": ("URL", "Number of '/'"), "nb_star": ("URL", "Contains '*'"), "nb_colon": ("URL", "Number of ':'"),
    "nb_comma": ("URL", "Number of ','"), "nb_semicolumn": ("URL", "Number of ';'"), "nb_dollar": ("URL", "Number of '$'"),
    "nb_space": ("URL", "Number of spaces / %20"), "nb_www": ("URL", "Words containing 'www'"),
    "nb_com": ("URL", "Words containing 'com'"), "nb_dslash": ("URL", "'//' appears inside the URL (redirect trick)"),
    "http_in_path": ("URL", "'http' appears in the path"), "https_token": ("URL", "Not served over HTTPS"),
    "ratio_digits_url": ("URL", "Share of digits in the URL"), "ratio_digits_host": ("URL", "Share of digits in the host"),
    "punycode": ("URL", "Punycode (xn--) host, possible homograph"), "port": ("URL", "Explicit port number"),
    "tld_in_path": ("URL", "Top-level domain appears in the path"), "tld_in_subdomain": ("URL", "Top-level domain appears in the subdomain"),
    "abnormal_subdomain": ("URL", "Abnormal 'www'-like subdomain (w1, ww-)"), "nb_subdomains": ("URL", "Number of subdomain levels (dots, max 3)"),
    "prefix_suffix": ("URL", "Hyphenated domain (brand-secure style)"), "random_domain": ("URL", "Domain looks randomly generated"),
    "shortening_service": ("URL", "URL-shortening service"), "path_extension": ("URL", "Path ends in .txt / .exe / .js"),
    "nb_redirection": ("URL", "Number of HTTP redirections"), "nb_external_redirection": ("URL", "Redirections to another domain"),
    "length_words_raw": ("URL", "Number of words in the URL"), "char_repeat": ("URL", "Repeated characters in words"),
    "shortest_words_raw": ("URL", "Shortest word in URL"), "shortest_word_host": ("URL", "Shortest word in host"),
    "shortest_word_path": ("URL", "Shortest word in path"), "longest_words_raw": ("URL", "Longest word in URL"),
    "longest_word_host": ("URL", "Longest word in host"), "longest_word_path": ("URL", "Longest word in path"),
    "avg_words_raw": ("URL", "Average word length in URL"), "avg_word_host": ("URL", "Average word length in host"),
    "avg_word_path": ("URL", "Average word length in path"), "phish_hints": ("URL", "Phishing hint words (login, signin, admin, ...)"),
    "domain_in_brand": ("URL", "Domain is a known brand"), "brand_in_subdomain": ("URL", "Brand name used in the subdomain"),
    "brand_in_path": ("URL", "Brand name used in the path"), "suspecious_tld": ("URL", "Suspicious top-level domain (.tk, .xyz, ...)"),
    "statistical_report": ("Host", "Host/IP in phishing statistics reports (2 = DNS failure)"),
    # ---------------- page content
    "nb_hyperlinks": ("Content", "Number of hyperlinks on the page"), "ratio_intHyperlinks": ("Content", "Share of internal links"),
    "ratio_extHyperlinks": ("Content", "Share of external links"), "ratio_nullHyperlinks": ("Content", "Share of null links"),
    "nb_extCSS": ("Content", "External CSS files"), "ratio_intRedirection": ("Content", "Internal redirections"),
    "ratio_extRedirection": ("Content", "External redirections"), "ratio_intErrors": ("Content", "Internal link errors"),
    "ratio_extErrors": ("Content", "External link errors"), "login_form": ("Content", "Login form present"),
    "external_favicon": ("Content", "Favicon loaded from another domain"), "links_in_tags": ("Content", "Links inside meta/script/link tags (%)"),
    "submit_email": ("Content", "Form submits to e-mail"), "ratio_intMedia": ("Content", "Internal media (%)"),
    "ratio_extMedia": ("Content", "External media (%)"), "sfh": ("Content", "Suspicious form handler"),
    "iframe": ("Content", "Invisible iframe"), "popup_window": ("Content", "Pop-up window"),
    "safe_anchor": ("Content", "Unsafe anchors (%)"), "onmouseover": ("Content", "onmouseover status-bar trick"),
    "right_clic": ("Content", "Right-click disabled"), "empty_title": ("Content", "Empty page title"),
    "domain_in_title": ("Content", "Domain name not in page title"), "domain_with_copyright": ("Content", "Domain not in copyright notice"),
    # ---------------- external services
    "whois_registered_domain": ("Host", "Domain not found in WHOIS"), "domain_registration_length": ("Host", "Days until domain expiry"),
    "domain_age": ("Host", "Domain age in days (-1 = unknown)"), "web_traffic": ("External", "Web-traffic rank (Alexa)"),
    "dns_record": ("Host", "No DNS record"), "google_index": ("External", "Not indexed by Google"),
    "page_rank": ("External", "Open PageRank score"),
}


def describe(feature: str) -> tuple[str, str]:
    return INFO.get(feature, ("Other", feature))


def short_name(feature: str) -> str:
    return feature
