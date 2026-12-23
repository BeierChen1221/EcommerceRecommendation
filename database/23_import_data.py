import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from getpass import getpass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
DB_NAME = "ecommerce_recommendation"


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def optional_int(value):
    text = "" if value is None else str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "<na>"}:
        return None
    number = Decimal(text)
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Invalid integer value: {value!r}")
    return int(number)


def optional_bool(value):
    text = "" if value is None else str(value).strip().lower()
    if text in {"true", "false"}:
        return text == "true"
    number = optional_int(value)
    if number is None:
        return None
    if number not in (0, 1):
        raise ValueError(f"Invalid availability value: {value!r}")
    return bool(number)


def prepare_dimensions(tree_path, metadata_path, events_path):
    categories = {}

    for row in read_csv(tree_path):
        cid = int(row["categoryid"])
        parent = optional_int(row["parentid"])
        entry = (parent, True)
        if cid in categories and categories[cid] != entry:
            raise ValueError(f"Conflicting category records: {cid}")
        categories[cid] = entry

    # Preserve parent IDs or assigned categories missing from the tree.
    for parent, _ in list(categories.values()):
        if parent is not None:
            categories.setdefault(parent, (None, False))

    items = {}
    for row in read_csv(metadata_path):
        item = int(row["itemid"])
        category = optional_int(row["categoryid"])
        available = optional_bool(row["available"])

        if item in items:
            raise ValueError(f"Duplicate metadata item: {item}")

        items[item] = (category, available)

        if category is not None:
            categories.setdefault(category, (None, False))

    users = set()
    event_count = 0

    for row in read_csv(events_path):
        users.add(int(row["visitorid"]))
        items.setdefault(int(row["itemid"]), (None, None))
        event_count += 1

    return categories, users, items, event_count


def event_rows(path):
    for row in read_csv(path):
        event = row["event"]
        if event not in {"view", "addtocart", "transaction"}:
            raise ValueError(f"Unexpected event: {event}")

        timestamp_ms = int(row["timestamp"])
        event_time = datetime.fromtimestamp(
            timestamp_ms / 1000, tz=timezone.utc
        )

        yield (
            int(row["visitorid"]),
            int(row["itemid"]),
            event,
            event_time,
            optional_int(row["transactionid"])
        )


def copy_rows(cursor, statement, rows, label, progress=100000):
    count = 0

    with cursor.copy(statement) as copy:
        for row in rows:
            copy.write_row(row)
            count += 1

            if count % progress == 0:
                print(f"{label}: {count:,} rows", flush=True)

    print(f"{label}: {count:,} rows copied", flush=True)
    return count


def metric_rows(path):
    for row in read_csv(path):
        alpha_text = (row["alpha"] or "").strip()
        alpha = None if alpha_text.lower() in {"", "nan", "none"} else float(alpha_text)

        yield (
            row["model"], "test", 10, 1000, alpha,
            float(row["precision"]),
            float(row["recall"]),
            float(row["ndcg"]),
            float(row["hit_rate"])
        )


def import_metrics(cursor):
    path = RESULTS_DIR / "neural_cf_comparison.csv"
    if not path.is_file():
        path = RESULTS_DIR / "model_evaluation.csv"

    rows = list(metric_rows(path))
    if not rows:
        raise ValueError("Evaluation result file is empty.")

    cursor.executemany(
        """
        INSERT INTO model_metrics (
            model_name, evaluation_split, top_k, sample_size,
            alpha, precision_score, recall_score, ndcg_score, hit_rate
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (model_name, evaluation_split, top_k)
        DO UPDATE SET
            sample_size = EXCLUDED.sample_size,
            alpha = EXCLUDED.alpha,
            precision_score = EXCLUDED.precision_score,
            recall_score = EXCLUDED.recall_score,
            ndcg_score = EXCLUDED.ndcg_score,
            hit_rate = EXCLUDED.hit_rate
        """, rows
    )
    print(f"Model metrics: {len(rows)} rows imported from {path.name}")


def import_database(args):
    import psycopg

    password = getpass("PostgreSQL password: ")
    print("Connecting to the project database...", flush=True)

    # Commit only after every import and validation succeeds.
    with psycopg.connect(
        host=args.host,
        port=args.port,
        dbname=DB_NAME,
        user=args.user,
        password=password,
        connect_timeout=10
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SET search_path TO public")
            cursor.execute("SELECT current_database()")
            if cursor.fetchone()[0] != DB_NAME:
                raise RuntimeError("Wrong database.")

            if args.metrics_only:
                import_metrics(cursor)
            else:
                cursor.execute("""
                    SELECT EXISTS (SELECT 1 FROM categories)
                        OR EXISTS (SELECT 1 FROM users)
                        OR EXISTS (SELECT 1 FROM items)
                        OR EXISTS (SELECT 1 FROM events)
                        OR EXISTS (SELECT 1 FROM model_metrics)
                """)
                if cursor.fetchone()[0]:
                    raise RuntimeError(
                        "Project tables are not empty. No existing rows were modified. "
                        "Use --metrics-only only to refresh model results."
                    )

                tree_path = RAW_DIR / "category_tree.csv"
                metadata_path = PROCESSED_DIR / "item_metadata.csv"
                events_path = PROCESSED_DIR / "events_clean.csv"

                print("Reading CSV files and preparing dimensions...", flush=True)
                categories, users, items, expected_events = prepare_dimensions(
                    tree_path, metadata_path, events_path
                )

                copy_rows(
                    cursor,
                    "COPY categories (category_id, parent_id, in_category_tree) FROM STDIN",
                    ((cid, parent, present) for cid, (parent, present) in sorted(categories.items())),
                    "Categories"
                )
                copy_rows(
                    cursor,
                    "COPY users (visitor_id) FROM STDIN",
                    ((uid,) for uid in sorted(users)),
                    "Users"
                )
                copy_rows(
                    cursor,
                    "COPY items (item_id, category_id, available_at_cutoff) FROM STDIN",
                    ((iid, cid, available) for iid, (cid, available) in sorted(items.items())),
                    "Items"
                )
                copied_events = copy_rows(
                    cursor,
                    "COPY events (visitor_id, item_id, event_type, event_time, transaction_id) FROM STDIN",
                    event_rows(events_path),
                    "Events"
                )
                if copied_events != expected_events:
                    raise RuntimeError("Event count does not match the source.")

                import_metrics(cursor)

                # Validate counts before committing.
                cursor.execute("SET CONSTRAINTS ALL IMMEDIATE")
                for table, expected in [
                    ("categories", len(categories)),
                    ("users", len(users)),
                    ("items", len(items)),
                    ("events", expected_events)
                ]:
                    # Table names are fixed by the script, never user input.
                    cursor.execute(f"SELECT COUNT(*) FROM {table}")
                    actual = cursor.fetchone()[0]
                    if actual != expected:
                        raise RuntimeError(f"{table}: {actual} != {expected}")
                    print(f"Verified {table}: {actual:,}")

        print("Committing database transaction...", flush=True)

    print("Database import completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5432)
    parser.add_argument("--user", default="postgres")
    parser.add_argument("--metrics-only", action="store_true")
    import_database(parser.parse_args())
