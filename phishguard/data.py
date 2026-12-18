"""
Download, load, clean, merge and split the email datasets.
Every source ends up with the same five columns:
source, sender, subject, body, label(0 = legit, 1 = phishing)
"""

import email
import hashlib
import json
import re
from email import policy
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MERGED_FILE = ROOT / "data" / "emails.parquet"
SAMPLE_FILE = ROOT / "data" / "sample" / "sample_emails.csv"
QUALITY_FILE = ROOT / "var" / "figures" / "data_quality.json"

COLUMNS = ["source", "sender", "subject", "body", "label"]
MAX_ROWS_PER_SOURCE = 20_000
ENRON_TOTAL_ROWS = 517_401
SEED = 42

# key: (kaggle handle, file inside it, url to cite in the report)
DATASETS = {
    "kaggle_phishing": ("subhajournal/phishingemails", "Phishing_Email.csv",
                        "https://www.kaggle.com/datasets/subhajournal/phishingemails"),
    "nazario": ("naserabdullahalam/phishing-email-dataset", "Nazario.csv",
                "https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset"),
    "nigerian_fraud": ("naserabdullahalam/phishing-email-dataset", "Nigerian_Fraud.csv",
                       "https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset"),
    "enron": ("wcukierski/enron-email-dataset", "emails.csv",
              "https://www.kaggle.com/datasets/wcukierski/enron-email-dataset"),
    "clinton": ("kaggle/hillary-clinton-emails", "Emails.csv",
                "https://www.kaggle.com/datasets/kaggle/hillary-clinton-emails"),
    "ceas08": ("naserabdullahalam/phishing-email-dataset", "CEAS_08.csv",
               "https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset"),
}
DEFAULT_SOURCES = ["kaggle_phishing", "nazario", "nigerian_fraud", "enron", "clinton"]
EXTRA_SOURCES = ["ceas08"]

BOILERPLATE_PATTERNS = [
    re.compile(r"UNCLASSIFIED\s+U\.S\.\s+Department\s+of\s+State\s+Case\s+No\.\s*[A-Z0-9-]+\s+"
               r"Doc\s+No\.\s*[A-Z0-9]+\s+Date:\s*\d{2}/\d{2}/\d{4}", re.IGNORECASE),
    re.compile(r"STATE\s+DEPT\.\s*-\s*PRODUCED\s+TO\s+HOUSE\s+SELECT\s+BENGHAZI\s+COMM\.?", re.IGNORECASE),
    re.compile(r"SUBJECT\s+TO\s+AGREEMENT\s+ON\s+SENSITIVE\s+INFORMATION\s*&\s*REDACTIONS\.?", re.IGNORECASE),
    re.compile(r"NO\s+FOIA\s+WAIVER\.?", re.IGNORECASE),
    re.compile(r"RELEASE\s+IN\s+(PART|FULL)", re.IGNORECASE),
    re.compile(r"\bCase\s+No\.\s*F-\d{4}-\d+", re.IGNORECASE),
    re.compile(r"\bDoc\s+No\.\s*C\d+", re.IGNORECASE),
    re.compile(r"\bUNCLASSIFIED\b", re.IGNORECASE),
]
SPACES = re.compile(r"[ \t]+")

def download(key):
    """Return a local path for one dataset."""
    handle, filename, url = DATASETS[key]
    manual = RAW_DIR / key / filename
    if manual.exists():
        return manual
    import kagglehub  # public datasets download without a Kaggle login

    path = Path(kagglehub.dataset_download(handle, path=filename))
    if path.is_dir():
        path = path / filename
    if not path.exists():
        raise FileNotFoundError(f"{key}: download failed, get it from {url} and put it in {manual}")
    return path
