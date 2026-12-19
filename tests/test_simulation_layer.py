import os
import pandas as pd
import yaml
from sqlalchemy import create_engine, text

cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
eng = create_engine(os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"]))
q = lambda s: pd.read_sql(text(s), eng)
KPI = "SELECT scenario, policy, csl, total_cost, holding_cost, rm_avg_onhand FROM fact_sim_kpi"

def test_ledger_shape():
    # 3 情景 × 3 策略 × (50 成品 + 46 物料) × 52 周
    d = q("""SELECT COUNT(*) n, COUNT(DISTINCT scenario) s, COUNT(DISTINCT policy) p FROM fact_sim_ledger""").iloc[0]
    assert (int(d.n), int(d.s), int(d.p)) == (44_928, 3, 3)
    assert int(q("""SELECT COUNT(*) n FROM (SELECT scenario, policy, material_code, week_id FROM fact_sim_ledger
                   GROUP BY 1,2,3,4 HAVING COUNT(*) > 1) t""").iloc[0, 0]) == 0

def test_no_negative_inventory():
    d = q("SELECT MIN(on_hand) lo, MIN(in_transit) lo_it FROM fact_sim_ledger").iloc[0]
    assert float(d.lo) >= -1e-9 and float(float(d.lo_it)) >= -1e-9

def test_p4_trades_inventory_for_service():
    # 动态安全库存必须以更高库存换取更高服务水平，否则策略没有意义；需求侧情景下都应成立
    # （LEAD_VAR 下 P3 会因"看不到在途延迟而重复下单"持有更多库存却服务更差，故不纳入此断言）
    for s in ["BASE", "DEMAND_SURGE"]:
        k = q(KPI + " WHERE scenario='" + s + "' AND policy IN ('P3','P4')").set_index("policy")
        assert k.loc["P4", "csl"] > k.loc["P3", "csl"], s
        assert k.loc["P4", "rm_avg_onhand"] > k.loc["P3", "rm_avg_onhand"], s
        assert k.loc["P4", "holding_cost"] > k.loc["P3", "holding_cost"], s

def test_lead_variance_term_helps_only_under_lead_variability():
    # P5 = P4 + 交期波动项：交期稳定时应与 P4 等价，交期波动时应明显更优
    k = q(KPI + " WHERE policy IN ('P4','P5')").pivot(index="scenario", columns="policy")
    assert abs(k.loc["BASE", ("csl", "P5")] - k.loc["BASE", ("csl", "P4")]) < 0.05
    assert k.loc["LEAD_VAR", ("csl", "P5")] - k.loc["LEAD_VAR", ("csl", "P4")] > 0.1
    assert k.loc["LEAD_VAR", ("total_cost", "P5")] < k.loc["LEAD_VAR", ("total_cost", "P4")]

def test_paired_simulation_shares_random_draws():
    # 同一情景下各策略共用随机序列（配对实验）：同一物料同一周的实际需求必须完全一致
    d = q("""SELECT scenario, material_code, week_id, COUNT(DISTINCT gross_req) g
             FROM fact_sim_ledger WHERE item_type='FG' GROUP BY 1,2,3 HAVING g > 1""")
    assert len(d) == 0
