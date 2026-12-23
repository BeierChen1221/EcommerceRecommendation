SELECT
    event_type,
    COUNT(*) AS event_count,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage
FROM events
GROUP BY event_type
ORDER BY event_count DESC;

SELECT
    (event_time AT TIME ZONE 'UTC')::date AS event_date,
    COUNT(DISTINCT visitor_id) AS active_users,
    COUNT(*) FILTER (
        WHERE event_type = 'view'
    ) AS views,
    COUNT(*) FILTER (
        WHERE event_type = 'addtocart'
    ) AS carts,
    COUNT(*) FILTER (
        WHERE event_type = 'transaction'
    ) AS transactions
FROM events
GROUP BY event_date
ORDER BY event_date;

SELECT
    i.category_id,
    COUNT(*) AS total_interactions,
    COUNT(DISTINCT e.visitor_id) AS unique_users,
    COUNT(*) FILTER (
        WHERE e.event_type = 'transaction'
    ) AS transactions
FROM events e
JOIN items i
    ON e.item_id = i.item_id
WHERE i.category_id IS NOT NULL
GROUP BY i.category_id
ORDER BY total_interactions DESC
LIMIT 10;

CREATE INDEX IF NOT EXISTS idx_events_user_time
ON events (visitor_id, event_time DESC);

CREATE INDEX IF NOT EXISTS idx_events_item
ON events (item_id);

CREATE INDEX IF NOT EXISTS idx_items_category
ON items (category_id);

ANALYZE events;
ANALYZE items;

SELECT
    model_name,
    precision_score,
    recall_score,
    ndcg_score,
    hit_rate
FROM model_metrics
WHERE evaluation_split = 'test'
  AND top_k = 10
ORDER BY ndcg_score DESC;