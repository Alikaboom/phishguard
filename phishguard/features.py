"""Turn an email into what the models read.

Layer 1 (Random Forest) gets numbers: links, IP hosts, HTML tags, urgency words ...
Layer 2 (Logistic Regression) gets text: subject, URLs, body.
"""

import ipaddress
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup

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
    subject = PUNCT_RE.sub(" ", subject.lower())
    return SPACES_RE.sub(" ", subject).strip()