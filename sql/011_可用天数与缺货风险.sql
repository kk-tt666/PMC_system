-- 011 可用天数与缺货风险：按最近一周库存位置与近 4 周需求，估算每个成品还能撑几天
-- 口径：库存位置 = 现有库存 + 在制/在途；可用天数 = 库存位置 ÷ 近 4 周平均周需求 × 7
--      < 7 天高风险，< 14 天中风险。成品按周生产、期末现有库存接近 0，所以必须算库存位置而不是只看现有量
-- 数据来自 P4 策略的滚动仿真流水（替换成 ERP 库存表即为生产可用版本）
USE pmc;

WITH ranked AS (
    SELECT material_code, week_id, on_hand, in_transit, gross_req, stockout,
           ROW_NUMBER() OVER (PARTITION BY material_code ORDER BY week_id DESC) AS rn
    FROM fact_sim_ledger
    WHERE policy = 'P4' AND item_type = 'FG'
)
SELECT
    r.material_code,
    m.material_name,
    ROUND(MAX(CASE WHEN r.rn = 1 THEN r.on_hand END))                       AS on_hand,
    ROUND(MAX(CASE WHEN r.rn = 1 THEN r.in_transit END))                    AS wip,
    ROUND(AVG(r.gross_req))                                                 AS avg_weekly_demand,
    ROUND((MAX(CASE WHEN r.rn = 1 THEN r.on_hand END)
          + MAX(CASE WHEN r.rn = 1 THEN r.in_transit END))
          / NULLIF(AVG(r.gross_req), 0) * 7, 1)                             AS days_of_cover,
    CASE WHEN (MAX(CASE WHEN r.rn = 1 THEN r.on_hand END) + MAX(CASE WHEN r.rn = 1 THEN r.in_transit END))
                / NULLIF(AVG(r.gross_req), 0) * 7 < 7  THEN '高'
         WHEN (MAX(CASE WHEN r.rn = 1 THEN r.on_hand END) + MAX(CASE WHEN r.rn = 1 THEN r.in_transit END))
                / NULLIF(AVG(r.gross_req), 0) * 7 < 14 THEN '中'
         ELSE '低' END                                                      AS stockout_risk,
    ROUND(SUM(r.stockout))                                                  AS stockout_4w
FROM ranked r
JOIN dim_material m ON m.material_code = r.material_code
WHERE r.rn <= 4
GROUP BY r.material_code, m.material_name
ORDER BY days_of_cover;
