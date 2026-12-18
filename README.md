# PhishGuard

Command-line phishing email detector. It scores each email with two machine-learning models, combines the two
scores, gives a verdict (PHISHING, SUSPICIOUS or LEGITIMATE) and logs every scan to a local SQLite database.

```
email -> features.py -> Layer 1: Random Forest on structural features (links, IP hosts, HTML, urgency words)
                     -> Layer 2: Logistic Regression on text (subject words, URL characters, body TF-IDF)
      -> model.fuse: P = w * P_rf + (1 - w) * P_lr
      -> P >= high: PHISHING    P >= low: SUSPICIOUS    otherwise: LEGITIMATE
      -> db.py (SQLite: scans, URLs, features, training runs)
```

The weight `w` and both thresholds are tuned on the validation split: `high` is the lowest score that keeps the
false-positive rate at or below 0.5%, `low` is the highest score that still catches 98% of phishing.

## Requirements

| Need | Details |
|---|---|
| OS | Windows 10/11 |
| Git | [git-scm.com](https://git-scm.com) |
| Python | 3.11 or newer; not needed beforehand, uv downloads it |
| uv | installed by the setup script if missing ([docs.astral.sh/uv](https://docs.astral.sh/uv/)) |
| Kaggle account | free, for the dataset downloads |
| Disk | about 3 GB free for the downloads |
| Memory | about 4 GB of free RAM for the full run (close other heavy programs first) |
| GPU | not needed; both models run on the CPU |

## Setup on a new device

### 1. Add a Kaggle API token

On [kaggle.com](https://www.kaggle.com), go to Settings, then API Tokens, then Generate New Token. The token starts
with `KGAT_`. 
Use one of these in PowerShell. For this terminal only:

```powershell
$env:KAGGLE_API_TOKEN = "<token>"
```

Or saved for this user, in `%USERPROFILE%\.kaggle\access_token`:

```powershell
New-Item -ItemType Directory -Force "$HOME\.kaggle" | Out-Null
Set-Content -Path "$HOME\.kaggle\access_token" -Value "<token>" -NoNewline -Encoding ascii
```

### 2. Run the setup script

The script installs uv if needed, installs the dependencies, creates the database, downloads and merges the datasets,
trains both layers, evaluates once on the test split and scans the example emails.

| Run | Command |
|---|---|
| Quick check (small synthetic sample, no downloads, under a minute) | `.\setup.ps1 --sample` |
| Full run (downloads and trains) | `.\setup.ps1` |

Run the quick check first. The full run ends by printing the fusion weight, both thresholds and the validation and
test F1 and false-positive rate.

### 3. Check it works

```powershell
uv run phishguard scan samples/eml   # 2 phishing and 2 legitimate example emails
uv run phishguard report
```

## Usage

```powershell
uv run phishguard scan <target>             # a .eml file, a folder of .eml files, or a CSV (sender, subject, body)
uv run phishguard report                    # verdict counts, recent scans, hosts in flagged emails
uv run phishguard report --limit 30
uv run phishguard review 3 confirmed        # analyst feedback: confirmed or false_positive
uv run phishguard build-data                # download, clean and merge the datasets again
uv run phishguard train --sample            # retrain on the sample
uv run phishguard train --final             # retrain on the merged dataset and score the test split once
uv run phishguard --help
```

## Output

| Path | Contents |
|---|---|
| `models/phishguard.joblib` | trained layers, fusion weight and thresholds |
| `var/phishguard.db` | SQLite: `scans`, `scan_urls`, `model_runs` |
| `var/figures/weight_curve.csv` | validation log loss for each fusion weight |
| `var/figures/ablation.csv` | baseline vs Random Forest vs Logistic Regression vs fused, on the test split |
| `var/figures/per_source.csv` | metrics for each dataset on its own |
| `var/figures/confusion_test.png` | confusion matrix on the test split |
| `var/figures/data_quality.json` | rows loaded, duplicates and label conflicts dropped, rows per source (full run only) |

`models/`, `var/` and `data/raw/` are ignored by git. A new copy of the project has no trained model, so run the
setup script before `scan`.

## Datasets

| Key | Labels | Source |
|---|---|---|
| `kaggle_phishing` | phishing and legitimate | [Phishing Emails](https://www.kaggle.com/datasets/subhajournal/phishingemails) |
| `nazario`, `nigerian_fraud` | phishing / fraud | [Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset) |
| `enron` | legitimate | [Enron Email Dataset](https://www.kaggle.com/datasets/wcukierski/enron-email-dataset) |
| `clinton` | legitimate | [Hillary Clinton Emails](https://www.kaggle.com/datasets/kaggle/hillary-clinton-emails) |

At most 20,000 emails are kept per source. Duplicate emails are removed, and an email that appears with both labels is
dropped. Release stamps in the Clinton emails are stripped so the model cannot recognise that source by its
boilerplate. The data is split 70/15/15 (train, validation, test), stratified by label. `data/sample/` and
`samples/eml/` contain synthetic emails for testing only.

## Project layout

| File | Does |
|---|---|
| `phishguard/data.py` | download, load, clean, merge and split the datasets |
| `phishguard/features.py` | text cleaning, URL extraction and the structural features |
| `phishguard/model.py` | both layers, the soft vote, weight and threshold tuning, save and load |
| `phishguard/evaluate.py` | metrics, ablation, per-source results, confidence intervals, confusion matrix |
| `phishguard/db.py` | SQLite schema and queries (parameterised, no string-built SQL) |
| `phishguard/main.py` | command line |
| `tests/` | pytest suite |
| `setup.ps1` | one-step setup |


