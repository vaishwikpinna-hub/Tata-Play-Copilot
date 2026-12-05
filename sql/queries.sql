-- Part A, Task 5: Analytical SQL Queries for Tata Play Copilot
-- Database: data/tatadata.db (tables: subscribers, recharges, plans)

-- =====================================================================
-- Q1 — REVENUE BY PLAN
-- =====================================================================
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS avg_amount_inr,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- =====================================================================
-- Q2 — SUBSCRIBERS WHO NEVER SUCCESSFULLY RECHARGED
-- =====================================================================
SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months,
    s.auto_renew,
    s.churned
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
   AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id ASC;

-- =====================================================================
-- Q3 — RANKING WITHIN A CITY
-- =====================================================================
WITH subscriber_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_successful_spend
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    city,
    subscriber_id,
    total_successful_spend,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_spend DESC
    ) AS spend_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_spend DESC
    ) AS spend_dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_spend DESC, subscriber_id ASC
    ) AS spend_row_number
FROM subscriber_spend
ORDER BY city ASC, spend_row_number ASC;

-- =====================================================================
-- Q4 — RUNNING TOTAL (SUBSCRIBER TP00010)
-- =====================================================================
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date ASC, recharge_id ASC;
