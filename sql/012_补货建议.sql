-- 012 补货建议：从 MRP 净需求计划生成"应下单"的物料清单
-- 逻辑：下单周 + 提前期 = 到货周；下单量 planned_release 记在下单周那行，净需求 net_req 记在到货周那行，
--      所以用自连接把两者拼到一行（到货周那行的 release_week 正好等于下单周的 week_id）
USE pmc;

SELECT
    p.material_code,
    m.material_name,
    m.item_type,
    p.week_id                                          AS release_week,    -- 应下单的周
    q.week_id                                          AS arrival_week,    -- 预计到货周 = 需要周
    p.lead_weeks,
    p.moq,
    ROUND(q.net_req)                                   AS net_req,         -- 到货周的净需求
    p.planned_release                                  AS order_qty,       -- 建议下单量（≥ 净需求，MOQ 整数倍）
    '库存位置不足以覆盖毛需求，按 MOQ 取整补货'           AS reason
FROM fact_mrp_plan p
JOIN fact_mrp_plan q
  ON q.plan_type = 'PERFECT' AND q.material_code = p.material_code
 AND q.release_week = p.week_id
JOIN dim_material m ON m.material_code = p.material_code
WHERE p.plan_type = 'PERFECT'
  AND p.planned_release > 0
ORDER BY p.release_week, p.item_type DESC, p.material_code;
