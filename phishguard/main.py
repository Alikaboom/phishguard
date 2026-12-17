"""
Command line: setup, build-data, train, scan, report, review.
"""

import argparse
import email
import sys
import pandas as pd
from email import policy
from pathlib import Path

def parse_eml(path):
    """Read one .eml file and parse {"source", "sender", "subject", "body"}. Prefers the HTML part (links matter)."""
    msg = email.message_from_bytes(Path(path).read_bytes(), policy=policy.default)
    part = msg.get_body(preferencelist=("html", "plain"))
    body = ""
    if part is not None:
        try:
            body = part.get_content()
        except Exception:
            body = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
    return {"source": str(path), "sender": str(msg.get("From", "")),
            "subject": str(msg.get("Subject", "")), "body": body}

def read_emails(target):
    """A .eml file, a folder of .eml files, or a CSV with sender/subject/body columns to a list of dicts."""
    target = Path(target)
    if target.is_dir():
        return [parse_eml(p) for p in sorted(target.rglob("*.eml"))]
    if target.suffix.lower() == ".eml":
        return [parse_eml(target)]
    if target.suffix.lower() == ".csv":
        import pandas as pd

        df = pd.read_csv(target).fillna("")
        rows = []
        for i, row in df.iterrows():
            rows.append({"source": f"{target}#{i}", "sender": str(row.get("sender", "")),
                         "subject": str(row.get("subject", "")), "body": str(row.get("body", ""))})
        return rows
    raise SystemExit(f"Unsupported input: {target} (use .eml, .csv or a folder)")

def build_parser():
    """Build and return the CLI argument parser for PhishGuard."""
    parser = argparse.ArgumentParser(prog="PhishGuard", description="Phishing email detection.")
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="build the dataset, train, evaluate once (used by setup.sh)")
    setup.add_argument("--sample", action="store_true", help="use the small synthetic sample, no downloads")
    sub.add_parser("build-data", help="download, clean and merge all datasets")
    train = sub.add_parser("train", help="train both layers and tune on validation")
    train.add_argument("--sample", action="store_true")
    train.add_argument("--final", action="store_true", help="also score the TEST split (do this once)")
    scan = sub.add_parser("scan", help="score .eml files, a folder, or a CSV")
    scan.add_argument("target")
    report = sub.add_parser("report", help="totals, recent scans, hosts in flagged mail")
    report.add_argument("--limit", type=int, default=15)
    review = sub.add_parser("review", help="mark a flagged scan as confirmed or false positive")
    review.add_argument("scan_id", type=int)
    review.add_argument("label", choices=["confirmed", "false_positive"])
    return parser

def main(argv=None):
    args = build_parser().parse_args(argv)
    commands = {"setup": cmd_setup, "build-data": cmd_build_data, "train": cmd_train,
                "scan": cmd_scan, "report": cmd_report, "review": cmd_review}
    commands[args.command](args)

def cmd_setup(args  ):
    db.connect()
    try:
        dataset = data.load_sample(args) if args.sample  else data.build_dataset(args)
    finally:
        db.close()

def cmd_build_data(args):
    """Builds the dataset and print row counts per source."""
    db.connect()
    try:
        dataset = data.build_dataset(args)
        for source, rows in dataset.items():
            print(f"{source}:{len(rows)}")
    finally:
        db.close()

def cmd_train(args):
    if args.sample:
        dataset = data.load_sample()
    elif data.MERGED_FILE.exists():
        dataset = pd.read_parquet(data.MERGED_FILE)
    else:
        raise SystemExit("No dataset yet: run `phishguard build-data` first, or use --sample.")
    run_training(dataset, final=args.final)

def run_training(dataset, final=False):
    """actual function would be implemented here"""
    connection = db.connect
    try:
        dataset = data.load_sample() if getattr(args, "sample", False) else data.build_dataset()
        train_DF, valid_DF, test_DF = data.split(dataset)
        trained_model = model.train(train_DF)
        L1_valid, L2_valid = model.predict_layers(trained_model, valid_DF)

    finally:
        connection.close()

def cmd_scan(args):
    """Loads the model, scan emails from the target, save results, and print summaries."""
    loaded_model = model.load()
    connection = db.connect()
    try:
        for email in read_emails(args.target):
            features = extract_structural_features(email)
            layer1_score = model.score(loaded_model,[features])[0]
            layer2_score = model.score(email)
            final_score, verdict = fuse(layer1_score, layer2_score)
            db.save_scan(connection, email, final_score, verdict)
            print(f"[{verdict}]: {email.get('subject','<no subject>')} score({final_score:.2f}) ")
    finally:
        connection.close()

def cmd_report(args):
    """Print verdict counts, recent scans, and top hosts."""
    db.connect()
    try:
        limit = getattr(args, "limit",15)
        print("---Verdict counts---")
        for verdict, count in db.verdict_counts.items():
            print(f"{verdict}:{count}")

        print(f"\n---Recent Scans(last {limit})---")
        for recent_scans in db.recent_scans(limit=limit):
            print(recent_scans)

        print(f"\n---Top Hosts---")
        for top_hosts in db.top_hosts():
            print(top_hosts)
    finally:
        db.close()

def cmd_review(args):
    """Marks a recent scan as reviewed and report whether it succeeded."""
    connection = db.connect()
    try:
        works = db.works_reviewed(connection, args.scan_id, args.label)
        if works:
            print(f"Scan {args.scan_id} is marked as {args.label}.")
        else:
            print(f"Failed: Scan {args.label} not found or updated.")
    finally:
        connection.close()

if __name__ == "__main__":
    main(sys.argv[1:])
