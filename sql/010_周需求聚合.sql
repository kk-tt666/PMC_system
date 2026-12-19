-- 010 周需求聚合：日销量 → ISO 周（周一起点），与 01_build_db.py 的 pandas 聚合口径一致
-- 要点：YEARWEEK(date, 3) 的 mode 3 = ISO 8601（周一为一周起点，第一周含 4 天以上），跨年不会错周
USE pmc;

SELECT
    CONCAT(YEARWEEK(date, 3) DIV 100, 'W', LPAD(YEARWEEK(date, 3) % 100, 2, '0')) AS week_id,
    store_id,
    item_id,
    SUM(qty) AS qty
FROM fact_demand_daily
GROUP BY 1, 2, 3
ORDER BY 1, 2, 3;

-- 校验：与已入库的周表逐序列比对，应返回 0 行差异
SELECT d.week_id, d.store_id, d.item_id, d.qty - w.qty AS diff
FROM (
    SELECT CONCAT(YEARWEEK(date, 3) DIV 100, 'W', LPAD(YEARWEEK(date, 3) % 100, 2, '0')) AS week_id,
           store_id, item_id, SUM(qty) AS qty
    FROM fact_demand_daily GROUP BY 1, 2, 3
) d
JOIN fact_demand_weekly w USING (week_id, store_id, item_id)
WHERE ABS(d.qty - w.qty) > 1e-9;
