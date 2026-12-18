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

def clean(table, source):
    """Bring any loaded frame to the common columns, remove empty email bodies."""
    table = table.copy()
    table["source"] = source
    for column in ["sender", "subject", "body"]:
        if column not in table:
            table[column] = ""
        table[column] = table[column].fillna("").astype(str)
    table = table[table["body"].str.strip() != ""]
    table = table[table["label"].isin([0, 1])]
    table["label"] = table["label"].astype(int)
    if len(table) > MAX_ROWS_PER_SOURCE:
        table = table.sample(n=MAX_ROWS_PER_SOURCE, random_state=SEED)
    return table[COLUMNS].reset_index(drop=True)

def load_kaggle_phishing(path):
    """phishingemails: columns 'Email Text' and 'Email Type'."""
    raw = pd.read_csv(path)
    labels = raw["Email Type"].str.strip().str.lower().map({"phishing email": 1, "safe email": 0})
    df = pd.DataFrame({"body": raw["Email Text"], "label": labels})
    return clean(df, "kaggle_phishing")

def merge(frames, report=None):
    """
    Join all sources and drop duplicate emails (same text, ignoring case and spaces).
    An email that appears with BOTH labels is dropped completely.
    If a dict is passed as report, it is filled with the counts for data_quality.json.
    """
    df = pd.concat(frames, ignore_index=True)
    rows_loaded = len(df)
    df["hash"] = df["body"].map(lambda t: hashlib.sha1(" ".join(t.lower().split()).encode()).hexdigest())
    labels_per_hash = df.groupby("hash")["label"].nunique()
    conflicting = labels_per_hash[labels_per_hash > 1].index
    conflict_rows = int(df["hash"].isin(conflicting).sum())
    df = df[~df["hash"].isin(conflicting)]
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset="hash").drop(columns="hash")
    if report is not None:
        report["rows_loaded"] = rows_loaded
        report["dropped_label_conflicts"] = conflict_rows
        report["dropped_duplicates"] = rows_before_dedup - len(df)
        report["rows_kept"] = len(df)
        report["per_source"] = {source: int(count) for source, count in df["source"].value_counts().items()}
    return df.reset_index(drop=True)


def column_or_blank(table, name):
    """The named column, or a column of empty strings when the file does not have it."""
    if name in table:
        return table[name]
    return pd.Series([""] * len(table), index=table.index)

def load_curated(path, source):
    """curated files (Nazario, Nigerian_Fraud, CEAS_08): sender, subject, body, label."""
    raw = pd.read_csv(path)
    raw.columns = [column.strip().lower() for column in raw.columns]
    if "label" in raw:
        labels = pd.to_numeric(raw["label"], errors="coerce")
    else:
        labels = 1  # phishing-only file without a label column
    table = pd.DataFrame({
        "sender": column_or_blank(raw, "sender"),
        "subject": column_or_blank(raw, "subject"),
        "body": column_or_blank(raw, "body"),
        "label": labels,
    })
    return clean(table, source)

def parse_raw_email(raw_text):
    """Enron 'message' column to (sender, subject, body)."""
    message = email.message_from_string(raw_text, policy=policy.default)
    sender = str(message.get("From", "") or "")
    subject = str(message.get("Subject", "") or "")
    part = message.get_body(preferencelist=("plain", "html")) if message.is_multipart() else message
    body = ""
    if part is not None:
        try:
            body = part.get_content()
        except Exception:
            payload = part.get_payload(decode=True)
            if isinstance(payload, bytes):
                body = payload.decode("utf-8", errors="replace")
            else:
                body = str(payload or "")
    return sender, subject, body

def load_enron(path):
    """
    emails.csv ('file', 'message')read in chunks and sample from every chunk.
    Sampling only the first rows would give the first few mailboxes, so each chunk is sampled.
    A small file (tests, partial download) is kept whole in case of interruption.
    """
    fraction = min(1.0, (MAX_ROWS_PER_SOURCE * 1.2) / ENRON_TOTAL_ROWS)
    sampled_chunks = []
    all_chunks = []
    rows_seen = 0
    for chunk in pd.read_csv(path, chunksize=50_000):
        rows_seen += len(chunk)
        if rows_seen <= MAX_ROWS_PER_SOURCE:
            all_chunks.append(chunk)
        sampled_chunks.append(chunk.sample(frac=fraction, random_state=SEED))
    if rows_seen <= MAX_ROWS_PER_SOURCE:
        chosen = pd.concat(all_chunks, ignore_index=True)
    else:
        chosen = pd.concat(sampled_chunks, ignore_index=True)
    senders, subjects, bodies = [], [], []
    for raw_text in chosen["message"]:
        sender, subject, body = parse_raw_email(str(raw_text))
        senders.append(sender)
        subjects.append(subject)
        bodies.append(body)
    table = pd.DataFrame({"sender": senders, "subject": subjects, "body": bodies, "label": 0})
    return clean(table, "enron")

def strip_boilerplate(text):
    """Remove the release stamps so the model cannot learn 'this looks like the Clinton file'."""
    if not isinstance(text, str):
        return ""
    for pattern in BOILERPLATE_PATTERNS:
        text = pattern.sub(" ", text)
    return SPACES.sub(" ", text).strip()

def load_clinton(path):
    """Emails.csv: ExtractedFrom, ExtractedSubject, ExtractedBodyText. All legitimate."""
    raw = pd.read_csv(path)
    subject_column = "ExtractedSubject" if "ExtractedSubject" in raw else "MetadataSubject"
    table = pd.DataFrame({
        "sender": column_or_blank(raw, "ExtractedFrom"),
        "subject": column_or_blank(raw, subject_column).map(strip_boilerplate),
        "body": column_or_blank(raw, "ExtractedBodyText").map(strip_boilerplate),
        "label": 0,
    })
    return clean(table, "clinton")

def load_sample():
    """The small synthetic CSV (data/sample) with source='sample'."""
    table = pd.read_csv(SAMPLE_FILE)
    table["source"] = "sample"
    for column in ["sender", "subject", "body"]:
        table[column] = table[column].fillna("").astype(str)
    return table[COLUMNS]

def load_source(key, path):
    """Pick the right loader for a dataset key."""
    if key == "kaggle_phishing":
        return load_kaggle_phishing(path)
    if key == "enron":
        return load_enron(path)
    if key == "clinton":
        return load_clinton(path)
    return load_curated(path, key)

def build_dataset(include_extra=False):
    """Download and load every source, merge, save emails.parquet and data_quality.json."""
    keys = DEFAULT_SOURCES + (EXTRA_SOURCES if include_extra else [])
    frames = []
    for key in keys:
        try:
            path = download(key)
        except Exception as error:
            print(f"skip {key}: {error}")
            continue
        print(f"load {key} <- {path}")
        frames.append(load_source(key, path))
    if not frames:
        raise SystemExit("No dataset could be loaded. Use --sample for the synthetic data.")
    report = {}
    dataset = merge(frames, report)
    MERGED_FILE.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(MERGED_FILE, index=False)
    QUALITY_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_FILE.write_text(json.dumps(report, indent=2))
    return dataset

def split(dataset):
    """Stratified 70/15/15 (train, validation, test), same phishing share in each."""
    train_set, rest = train_test_split(dataset, train_size=0.70, stratify=dataset["label"], random_state=SEED)
    valid_set, test_set = train_test_split(rest, train_size=0.50, stratify=rest["label"],
                                                random_state=SEED)
    return (train_set.reset_index(drop=True), valid_set.reset_index(drop=True),
            test_set.reset_index(drop=True))
