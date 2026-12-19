-- 014 策略对比：P3（零安全库存）/ P4（动态安全库存）/ P5（动态安全库存 + 交期波动项）按成品配对比较
-- 配对比较 = 同一需求序列、同一起点下的差值，比"各自平均"更能说明策略在哪些成品上有效
-- 把 scenario 改成 'LEAD_VAR' 可以看到 P5 相对 P4 的优势
USE pmc;

WITH paired AS (
    SELECT
        material_code,
        SUM(CASE WHEN policy = 'P3' THEN stockout ELSE 0 END) AS so_p3,
        SUM(CASE WHEN policy = 'P4' THEN stockout ELSE 0 END) AS so_p4,
        SUM(CASE WHEN policy = 'P5' THEN stockout ELSE 0 END) AS so_p5,
        SUM(CASE WHEN policy = 'P3' THEN gross_req ELSE 0 END) AS demand,
        AVG(CASE WHEN policy = 'P4' THEN on_hand ELSE 0 END)   AS avg_onhand_p4,
        AVG(CASE WHEN policy = 'P5' THEN on_hand ELSE 0 END)   AS avg_onhand_p5
    FROM fact_sim_ledger
    WHERE item_type = 'FG' AND scenario = 'BASE'
    GROUP BY material_code
)
SELECT
    material_code,
    ROUND(so_p3)                                   AS stockout_p3,
    ROUND(so_p4)                                   AS stockout_p4,
    ROUND(so_p5)                                   AS stockout_p5,
    ROUND((so_p3 - so_p4) / NULLIF(so_p3, 0), 3)   AS reduction_p4,  -- P4 缺货削减比例
    ROUND((so_p4 - so_p5) / NULLIF(so_p4, 0), 3)   AS reduction_p5,  -- P5 在 P4 基础上再削减的比例
    ROUND(avg_onhand_p4, 1)                        AS avg_onhand_p4,
    ROUND(avg_onhand_p5, 1)                        AS avg_onhand_p5,
    RANK() OVER (ORDER BY so_p3 - so_p4 DESC)      AS rank_by_saving,
    CASE WHEN so_p3 = 0 THEN 'P3 已无缺货'
         WHEN so_p4 >= so_p3 THEN 'P4 未改善' ELSE 'P4 有效' END AS verdict
FROM paired
ORDER BY rank_by_saving;
