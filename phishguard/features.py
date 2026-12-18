"""Turn an email into what the models read.

Layer 1 (Random Forest) gets numbers: links, IP hosts, HTML tags, urgency words ...
Layer 2 (Logistic Regression) gets text: subject, URLs, body.
"""

import ipaddress
import re
from urllib.parse import urlparse
import pandas as pd
from bs4 import BeautifulSoup

URL_expression = re.compile(r"""(?:https?://|www\.)[^\s<>"')\]]+""", re.IGNORECASE)
Punct_expression = re.compile(r"[^\w\s]")
Spaces_expression = re.compile(r"\s+")
URL_token = " urltoken "
HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*>")

URGENCY_WORDS = ["urgent", "immediately", "verify", "suspended", "locked", "confirm",
                 "password", "account", "click", "winner", "unusual activity"]

FEATURE_NAMES = ["num_links", "num_ip_links", "max_host_length", "num_html_tags", "has_form",
                 "num_exclamations", "uppercase_ratio", "urgency_words", "body_length",
                 "sender_has_digits"]

def extract_urls(body):
    """All URLs in href attributes and in the plain text, no duplicates, no mailto."""
    if not isinstance(body, str) or not body:
        return []
    found = []
    if "<" in body and ">" in body:
        soup = BeautifulSoup(body, "html.parser")
        for a in soup.find_all("a", href=True):
            found.append(a["href"].strip())
    for match in URL_expression.finditer(body):
        found.append(match.group(0).rstrip(".,;:"))
    urls = []
    for url in found:
        if url and url not in urls and not url.lower().startswith(("mailto:", "#")):
            urls.append(url)
    return urls

def url_host(url):
    """'http://Sub.Example.com/x' to 'sub.example.com'"""
    if url.lower().startswith("www."):
        url = "http://" + url
    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def is_ip_host(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def clean_subject(subject):
    """Lower-case, no punctuation, single spaces."""
    if not isinstance(subject, str):
        return ""
    subject = Punct_expression.sub(" ", subject.lower())
    return Spaces_expression.sub(" ", subject).strip()

def clean_body(body, remove_stopwords=False):
    """HTML -> visible text, lower-case, every URL -> one token, single spaces.

    Stop words stay by default: 'click here now' or 'verify your account' are made of them.
    """
    if not isinstance(body, str) or not body:
        return ""
    if "<" in body and ">" in body:
        body = BeautifulSoup(body, "html.parser").get_text(" ")
    text = URL_expression.sub(URL_token, body.lower())
    text = Spaces_expression.sub(" ", text).strip()
    if remove_stopwords:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        kept_words = []
        for word in text.split():
            if word not in ENGLISH_STOP_WORDS:
                kept_words.append(word)
        text = " ".join(kept_words)
    return text


def url_text(body):
    """All URLs of the email as one lower-case string (feeds a character n-gram vectorizer)."""
    return " ".join(extract_urls(body)).lower()

def add_text_columns(emails, remove_stopwords=False):
    """Copy of the table with subject_clean, body_clean and url_text (what Layer 2 reads)."""
    table = emails.copy()
    table["subject_clean"] = table["subject"].map(clean_subject)
    table["body_clean"] = table["body"].map(lambda body: clean_body(body, remove_stopwords))
    table["url_text"] = table["body"].map(url_text)
    return table

def feature_matrix(emails):
    """One row of structural features per email, columns = FEATURE_NAMES (what Layer 1 reads)."""
    rows = []
    for sender, subject, body in zip(emails["sender"], emails["subject"], emails["body"]):
        rows.append(structural_features(sender, subject, body))
    return pd.DataFrame(rows, columns=FEATURE_NAMES).astype(float)

def structural_features(sender, subject, body):
    """The numbers in FEATURE_NAMES for one email, all floats, safe on empty input."""
    sender = sender if isinstance(sender, str) else ""
    subject = subject if isinstance(subject, str) else ""
    body = body if isinstance(body, str) else ""
    lower_body = body.lower()

    urls = extract_urls(body)
    hosts = [url_host(url) for url in urls]
    ip_links = 0
    longest_host = 0
    for host in hosts:
        if is_ip_host(host):
            ip_links += 1
        longest_host = max(longest_host, len(host))

    letters = [character for character in body if character.isalpha()]
    uppercase_letters = [character for character in letters if character.isupper()]
    urgency_count = 0
    for word in URGENCY_WORDS:
        urgency_count += lower_body.count(word) + subject.lower().count(word)
    sender_name = sender.split("@")[0]

    return {
        "num_links": float(len(urls)),
        "num_ip_links": float(ip_links),
        "max_host_length": float(longest_host),
        "num_html_tags": float(len(HTML_TAG_RE.findall(body))),
        "has_form": float("<form" in lower_body),
        "num_exclamations": float(body.count("!")),
        "uppercase_ratio": float(len(uppercase_letters) / len(letters)) if letters else 0.0,
        "urgency_words": float(urgency_count),
        "body_length": float(len(body)),
        "sender_has_digits": float(any(character.isdigit() for character in sender_name)),
    }
