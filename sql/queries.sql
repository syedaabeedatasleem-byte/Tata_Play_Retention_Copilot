
-- Q1: Successful recharge revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;


-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- Q3: Ranking subscribers within each city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(
            CASE WHEN r.status = 'success'
                 THEN r.amount_inr ELSE 0 END
        ), 0) AS total_successful_recharge_inr
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_successful_recharge_inr,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC
    ) AS rank_value,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC
    ) AS dense_rank_value,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC,
                 subscriber_id
    ) AS row_number_value
FROM subscriber_totals
ORDER BY city, rank_value, subscriber_id;


-- Q4: Running total for TP00010
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
