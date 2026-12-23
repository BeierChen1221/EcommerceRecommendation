-- Categories

CREATE TABLE IF NOT EXISTS categories (
    category_id INTEGER PRIMARY KEY,
    parent_id INTEGER REFERENCES categories(category_id)
        DEFERRABLE INITIALLY DEFERRED,
    in_category_tree BOOLEAN NOT NULL DEFAULT TRUE
);

-- Users

CREATE TABLE IF NOT EXISTS users (
    visitor_id INTEGER PRIMARY KEY
);

-- Items

CREATE TABLE IF NOT EXISTS items (
    item_id INTEGER PRIMARY KEY,
    category_id INTEGER REFERENCES categories(category_id),
    available_at_cutoff BOOLEAN
);

-- User interaction events

CREATE TABLE IF NOT EXISTS events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    visitor_id INTEGER NOT NULL REFERENCES users(visitor_id),
    item_id INTEGER NOT NULL REFERENCES items(item_id),
    event_type VARCHAR(20) NOT NULL,
    event_time TIMESTAMPTZ NOT NULL,
    transaction_id INTEGER,

    CHECK (
        event_type IN ('view', 'addtocart', 'transaction')
    )
);

-- Model evaluation results

CREATE TABLE IF NOT EXISTS model_metrics (
    model_name VARCHAR(50) NOT NULL,
    evaluation_split VARCHAR(20) NOT NULL,
    top_k INTEGER NOT NULL CHECK (top_k > 0),
    sample_size INTEGER NOT NULL CHECK (sample_size > 0),

    alpha DOUBLE PRECISION,
    precision_score DOUBLE PRECISION NOT NULL,
    recall_score DOUBLE PRECISION NOT NULL,
    ndcg_score DOUBLE PRECISION NOT NULL,
    hit_rate DOUBLE PRECISION NOT NULL,

    PRIMARY KEY (
        model_name,
        evaluation_split,
        top_k
    ),

    CHECK (alpha BETWEEN 0 AND 1),
    CHECK (precision_score BETWEEN 0 AND 1),
    CHECK (recall_score BETWEEN 0 AND 1),
    CHECK (ndcg_score BETWEEN 0 AND 1),
    CHECK (hit_rate BETWEEN 0 AND 1)
);