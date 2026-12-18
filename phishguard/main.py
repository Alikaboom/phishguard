"""
Command line: setup, build-data, train, scan, report, review.
"""
from phishguard import data, db, evaluate, features, model
import argparse
import email
import sys
from email import policy
from pathlib import Path
import pandas as pd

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
        df = pd.read_csv(target).fillna("")
        rows = []
        for i, row in df.iterrows():
            rows.append({"source": f"{target}#{i}", "sender": str(row.get("sender", "")),
                         "subject": str(row.get("subject", "")), "body": str(row.get("body", ""))})
        return rows
    raise SystemExit(f"Unsupported input: {target} (use .eml, .csv or a folder)")

def build_parser():
    """Build and return the CLI argument parser for PhishGuard."""
    parser = argparse.ArgumentParser(prog="phishguard", description="Phishing email detection.")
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

def cmd_setup(args):
    """Database, dataset, training and the one final test run."""
    connection = db.connect()
    connection.close()
    dataset = data.load_sample() if args.sample else data.build_dataset()
    run_training(dataset, final=True)

def cmd_build_data(args):
    """Builds the dataset and print row counts per source."""
    connection = db.connect()
    try:
        dataset = data.build_dataset()
        print(dataset["source"].value_counts())
    finally:
        connection.close()

def cmd_train(args):
    """Train on the sample or the merged dataset; --final also scores the test split once."""
    if args.sample:
        dataset = data.load_sample()
    elif data.MERGED_FILE.exists():
        dataset = pd.read_parquet(data.MERGED_FILE)
    else:
        raise SystemExit("No dataset yet: run `phishguard build-data` first, or use --sample.")
    run_training(dataset, final=args.final)

def run_training(dataset, final=False):
    """Train both layers, tune weight and thresholds on validation, optionally score the test set once."""
    evaluate.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_set, validation_set, test_set = data.split(dataset)
    trained_model = model.train(train_set)
    validation_labels = validation_set["label"].to_numpy()
    forest_scores, regression_scores = model.predict_layers(trained_model, validation_set)
    trained_model["weight"], weight_history = model.tune_weight(forest_scores, regression_scores, validation_labels)
    pd.DataFrame(weight_history).to_csv(evaluate.FIGURES_DIR / "weight_curve.csv", index=False)
    validation_scores = model.fuse(forest_scores, regression_scores, trained_model["weight"])
    trained_model["high"], trained_model["low"] = model.tune_thresholds(validation_scores, validation_labels)
    results = {"validation": evaluate.metrics(validation_labels, validation_scores, trained_model["high"])}

    #Test split is scored only on the final run, after every setting is fixed, so it stays unseen
    if final:
        test_labels = test_set["label"].to_numpy()
        test_forest_scores, test_regression_scores = model.predict_layers(trained_model, test_set)
        test_scores = model.fuse(test_forest_scores, test_regression_scores, trained_model["weight"])
        results["test"] = evaluate.metrics(test_labels, test_scores, trained_model["high"])
        phishing_share = float(train_set["label"].mean())
        ablation_table = evaluate.ablation(test_forest_scores, test_regression_scores, test_scores, test_labels, trained_model["high"], phishing_share)
        ablation_table.to_csv(evaluate.FIGURES_DIR / "ablation.csv", index=False)

        # Break down results by dataset source
        source_table = evaluate.per_source(test_set, test_scores, trained_model["high"])
        source_table.to_csv(evaluate.FIGURES_DIR / "per_source.csv", index=False)
        test_predictions = (test_scores >= trained_model["high"]).astype(int)
        evaluate.plot_confusion(test_labels, test_predictions, "confusion_test.png", "Test set")

    model.save(trained_model)
    connection = db.connect()

    try:
        settings = {"weight": trained_model["weight"], "high": trained_model["high"],
                    "low": trained_model["low"]}
        db.save_model_run(connection, settings, results)
    finally:
        connection.close()
    print(f"weight={trained_model['weight']:.2f}  high={trained_model['high']:.2f}  low={trained_model['low']:.2f}")
    print(f"validation F1={results['validation']['f1']:.3f}  "
          f"false-positive rate={results['validation']['false_positive_rate']:.3f}")
    if final:
        print(f"test F1={results['test']['f1']:.3f}  "
              f"false-positive rate={results['test']['false_positive_rate']:.3f}")
    return trained_model

def cmd_scan(args):
    """Loads the model, scan emails from the target, save results, and print summaries."""
    loaded_model = model.load()
    connection = db.connect()
    try:
        for message in read_emails(args.target):
            message_features = features.structural_features(message["sender"], message["subject"], message["body"])
            forest_scores, regression_scores = model.predict_layers(loaded_model, pd.DataFrame([message]))
            forest_score = float(forest_scores[0])
            regression_score = float(regression_scores[0])
            final_score = float(model.fuse(forest_score, regression_score, loaded_model["weight"]))
            verdict = model.verdict(final_score, loaded_model["high"], loaded_model["low"])
            urls = []
            for url in features.extract_urls(message["body"]):
                host = features.url_host(url)
                urls.append((url, host, features.is_ip_host(host)))
            scores = {"rf": forest_score, "lr": regression_score, "final": final_score}
            scan_id = db.save_scan(connection, message, scores, verdict, message_features, urls)
            print(f"#{scan_id} [{verdict}]: {message.get('subject') or '<no subject>'} score({final_score:.2f})")
    finally:
        connection.close()

def cmd_report(args):
    """Print verdict counts, recent scans, and top hosts."""
    connection = db.connect()
    try:
        print("---Verdict counts---")
        for verdict, count in db.verdict_counts(connection).items():
            print(f"{verdict}: {count}")

        print(f"\n---Recent Scans(last {args.limit})---")
        for scan in db.recent_scans(connection, args.limit):
            print(f"#{scan['id']} {scan['scanned_at']} {scan['verdict']:<10} {scan['score']:.2f} "
                  f"{scan['subject']}")

        print("\n--- Hosts in flagged emails ---")
        for host in db.top_hosts(connection):
            print(f"{host['host']}: {host['count']}")
    finally:
        connection.close()

def cmd_review(args):
    """Marks a recent scan as reviewed and report whether it succeeded."""
    connection = db.connect()
    try:
        works = db.mark_reviewed(connection, args.scan_id, args.label)
        if works:
            print(f"Scan {args.scan_id} is marked as {args.label}.")
        else:
            print(f"Failed: Scan {args.scan_id} not found or updated.")
    finally:
        connection.close()

if __name__ == "__main__":
    main(sys.argv[1:])
