-- 013 KPI 汇总：一条 SQL 从仿真流水算出各策略的服务水平与成本（不依赖预聚合的 fact_sim_kpi）
-- 口径：Fill Rate = 1 − 缺货量/需求；CSL = 无缺货的(成品×周)占比；持有成本 = Σ(期末库存 × 单价 × 20%/52)
USE pmc;

SELECT
    l.policy,
    ROUND(1 - SUM(l.stockout) / SUM(l.gross_req), 4)            AS fill_rate,
    ROUND(1 - SUM(l.stockout > 0) / COUNT(*), 3)                AS csl,
    ROUND(SUM(l.stockout))                                      AS stockout_qty,
    ROUND(SUM(l.stockout * (m.price - m.unit_cost)))            AS stockout_cost,
    ROUND(SUM(l.on_hand * m.unit_cost * 0.2 / 52))              AS fg_holding_cost,
    COUNT(DISTINCT l.material_code)                             AS n_fg
FROM fact_sim_ledger l
JOIN dim_material m ON m.material_code = l.material_code
WHERE l.item_type = 'FG'
GROUP BY l.policy
ORDER BY l.policy;

-- 与 fact_sim_kpi 对账：本查询按全程 52 周计算，fact_sim_kpi 的库存/持有成本剔除了前 5 周启动期，
-- 所以 Fill Rate / CSL 接近但不完全相同（kpi 表：P3 0.9937/0.701，P4 0.9989/0.943）
SELECT policy, fill_rate, csl, ROUND(holding_cost) AS holding_cost, ROUND(total_cost) AS total_cost
FROM fact_sim_kpi
ORDER BY FIELD(policy, 'PERFECT', 'P3', 'P4');
