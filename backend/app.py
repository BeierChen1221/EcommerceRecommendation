"""Local API and dashboard for the RetailRocket project."""
import importlib
import logging
import os
import sys
from datetime import datetime, timezone
from functools import lru_cache
from getpass import getpass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
CUTOFF = datetime(2015, 8, 18, 4, 23, 20, 445000, tzinfo=timezone.utc)
DB_CONFIG = {}
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RetailRocket Recommendation API", version="1.0")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


def query(sql, params=()):
    import psycopg
    from psycopg.rows import dict_row

    try:
        with psycopg.connect(**DB_CONFIG, row_factory=dict_row) as conn:
            # API only reads the database.
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SET LOCAL statement_timeout = '60s'")
                cur.execute("SET LOCAL search_path TO public")
                cur.execute(sql, params)
                return cur.fetchall()
    except psycopg.Error as exc:
        logger.warning("Database query failed: %s", type(exc).__name__)
        raise HTTPException(503, "Database unavailable or query timed out.") from exc


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health():
    query("SELECT 1")
    return {"database": "connected", "ncf_available": (DATA_DIR / "neural_cf.pt").is_file()}


@lru_cache(maxsize=1)
def overview_data():
    return query("""
        SELECT
            (SELECT COUNT(*) FROM users) AS users,
            (SELECT COUNT(*) FROM items) AS items,
            (SELECT COUNT(*) FROM categories) AS categories,
            COUNT(*) AS events,
            COUNT(*) FILTER (WHERE event_type = 'view') AS views,
            COUNT(*) FILTER (WHERE event_type = 'addtocart') AS carts,
            COUNT(*) FILTER (WHERE event_type = 'transaction') AS transactions
        FROM events
    """)[0]


@app.get("/api/overview")
def overview():
    return overview_data()


@lru_cache(maxsize=1)
def activity_data():
    return query("""
        SELECT (event_time AT TIME ZONE 'UTC')::date AS event_date,
            COUNT(*) AS events,
            COUNT(DISTINCT visitor_id) AS active_users,
            COUNT(*) FILTER (WHERE event_type = 'view') AS views,
            COUNT(*) FILTER (WHERE event_type = 'addtocart') AS carts,
            COUNT(*) FILTER (WHERE event_type = 'transaction') AS transactions
        FROM events GROUP BY event_date ORDER BY event_date
    """)


@app.get("/api/activity")
def activity():
    return activity_data()


@lru_cache(maxsize=1)
def category_data():
    return query("""
        SELECT i.category_id, COUNT(*) AS interactions,
            COUNT(*) FILTER (WHERE e.event_type = 'transaction') AS transactions
        FROM events e JOIN items i ON e.item_id = i.item_id
        WHERE i.category_id IS NOT NULL
        GROUP BY i.category_id
        ORDER BY interactions DESC, i.category_id LIMIT 10
    """)


@app.get("/api/categories")
def categories():
    return category_data()


@app.get("/api/metrics")
def metrics():
    return query("""
        SELECT model_name, evaluation_split, top_k, sample_size, alpha,
            precision_score AS precision, recall_score AS recall,
            ndcg_score AS ndcg, hit_rate
        FROM model_metrics
        WHERE evaluation_split = 'test' AND top_k = 10
        ORDER BY ndcg_score DESC, model_name
    """)


@app.get("/api/history/{user_id}")
def history(user_id: int):
    rows = query("""
        SELECT e.item_id, e.event_type, e.event_time, i.category_id,
            e.event_time <= %s AS training_event
        FROM events e JOIN items i ON e.item_id = i.item_id
        WHERE e.visitor_id = %s
        ORDER BY e.event_time DESC, e.event_id DESC LIMIT 100
    """, (CUTOFF, user_id))
    summary = query("""
        SELECT COUNT(*) AS events,
            COUNT(DISTINCT item_id) AS unique_items,
            COUNT(*) FILTER (WHERE event_type = 'view') AS views,
            COUNT(*) FILTER (WHERE event_type = 'addtocart') AS carts,
            COUNT(*) FILTER (WHERE event_type = 'transaction') AS transactions
        FROM events WHERE visitor_id = %s
    """, (user_id,))[0]
    return {"user_id": user_id, "summary": summary, "history": rows, "limit": 100}


@lru_cache(maxsize=1)
def load_traditional():
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    try:
        return importlib.import_module("18_hybrid_recommendation")
    except (ImportError, OSError, ValueError) as exc:
        logger.exception("Recommendation model unavailable")
        raise HTTPException(503, "Traditional model artifacts are missing or invalid.") from exc


def trained_user_index(engine, user_id):
    import numpy as np
    index = int(np.searchsorted(engine.user_ids, user_id))
    if index < len(engine.user_ids) and int(engine.user_ids[index]) == user_id:
        return index
    return None


def popularity_rows(engine, user_index):
    seen = set()
    if user_index is not None:
        seen = set(engine.interaction_matrix.getrow(user_index).indices)
    rows = []
    for idx in engine.popularity_order:
        if idx not in seen:
            rows.append({
                "item_id": int(engine.item_ids[idx]),
                "score": float(engine.popularity_scores[idx]),
                "source": "Popularity"
            })
        if len(rows) == 10:
            break
    return rows


@lru_cache(maxsize=1)
def load_neural():
    import torch

    if not (DATA_DIR / "neural_cf.pt").is_file():
        raise HTTPException(409, "NCF is not trained yet. Run script 20 first.")
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    neural = importlib.import_module("20_neural_cf")
    evaluator = importlib.import_module("21_neural_cf_evaluation")
    checkpoint = torch.load(
        DATA_DIR / "neural_cf.pt", map_location="cpu", weights_only=True
    )
    engine = load_traditional()
    if (checkpoint["n_users"], checkpoint["n_items"]) != engine.interaction_matrix.shape:
        raise HTTPException(503, "NCF checkpoint does not match current training data.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    model = neural.NeuralCF(
        checkpoint["n_users"], checkpoint["n_items"], checkpoint["embedding_dim"]
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    all_items = torch.arange(len(engine.item_ids), device=device, dtype=torch.long)
    return torch, model, evaluator, all_items


def neural_rows(engine, user_index):
    import numpy as np
    torch, model, evaluator, all_items = load_neural()
    history_row = engine.interaction_matrix.getrow(user_index)
    ids = evaluator.recommend(
        model, user_index, history_row, all_items, engine.item_ids, 32768
    )
    item_indices = np.searchsorted(engine.item_ids, ids)
    item_tensor = torch.as_tensor(item_indices, device=all_items.device, dtype=torch.long)
    with torch.inference_mode():
        logits = model(torch.full_like(item_tensor, user_index), item_tensor).cpu().tolist()
    return [
        {"item_id": int(i), "score": float(s), "source": "NeuralCF"}
        for i, s in zip(ids, logits)
    ]


@app.get("/api/recommend/{user_id}")
def recommend(user_id: int, model: Literal[
    "Popularity", "ItemCF", "Content-Based", "Hybrid", "NeuralCF"
] = "Hybrid", alpha: float = Query(default=0.5, ge=0.0, le=1.0)):
    engine = load_traditional()
    index = trained_user_index(engine, user_id)

    if model == "NeuralCF" and not (DATA_DIR / "neural_cf.pt").is_file():
        raise HTTPException(409, "NCF is not trained yet.")
    if model == "Popularity" or index is None:
        rows = popularity_rows(engine, index)
        score_type = "Weighted popularity"
    elif model == "NeuralCF":
        rows = neural_rows(engine, index)
        score_type = "NCF logit (ranking score)"
    else:
        weight = {"ItemCF": 1.0, "Content-Based": 0.0, "Hybrid": alpha}[model]
        result = engine.recommend(user_id, alpha=weight, top_k=10)
        rows = [
            {
                "item_id": int(row.itemid),
                "score": float(row.score),
                "source": model if float(row.score) > 0 else "Popularity fallback"
            }
            for row in result.itertuples(index=False)
        ]
        score_type = "Normalized recommendation score"

    if rows:
        details = query("""
            SELECT item_id, category_id, available_at_cutoff
            FROM items WHERE item_id = ANY(%s)
        """, ([row["item_id"] for row in rows],))
        by_id = {row["item_id"]: row for row in details}
        for rank, row in enumerate(rows, 1):
            row.update(by_id.get(row["item_id"], {}))
            row["rank"] = rank

    return {
        "user_id": user_id,
        "model": model,
        "alpha": alpha if model == "Hybrid" else None,
        "cold_start": index is None,
        "score_type": score_type,
        "recommendations": rows
    }


def configure_database():
    DB_CONFIG.update({
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "dbname": "ecommerce_recommendation",
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD") or getpass("PostgreSQL password: "),
        "connect_timeout": 10
    })


if __name__ == "__main__":
    import uvicorn
    configure_database()
    print("Dashboard: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
