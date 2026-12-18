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
