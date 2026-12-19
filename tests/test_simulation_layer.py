import os
import pandas as pd
import yaml
from sqlalchemy import create_engine, text

cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
eng = create_engine(os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"]))
q = lambda s: pd.read_sql(text(s), eng)

def test_ledger_shape():
    # 2 策略 × (50 成品 + 46 物料) × 52 周
    d = q("SELECT COUNT(*) n, COUNT(DISTINCT policy) p FROM fact_sim_ledger").iloc[0]
    assert (int(d.n), int(d.p)) == (9_984, 2)
    assert int(q("""SELECT COUNT(*) n FROM (SELECT policy, material_code, week_id FROM fact_sim_ledger
                   GROUP BY 1,2,3 HAVING COUNT(*) > 1) t""").iloc[0, 0]) == 0

def test_no_negative_inventory():
    d = q("SELECT MIN(on_hand) lo, MIN(in_transit) lo_it FROM fact_sim_ledger").iloc[0]
    assert float(d.lo) >= -1e-9 and float(d.lo_it) >= -1e-9

def test_p4_trades_inventory_for_service():
    # 动态安全库存必须以更高库存换取更高服务水平，否则策略没有意义
    k = q("SELECT policy, csl, fg_avg_onhand, rm_avg_onhand, holding_cost FROM fact_sim_kpi "
          "WHERE policy IN ('P3','P4')").set_index("policy")
    assert k.loc["P4", "csl"] > k.loc["P3", "csl"]
    assert k.loc["P4", "rm_avg_onhand"] > k.loc["P3", "rm_avg_onhand"]
    assert k.loc["P4", "holding_cost"] > k.loc["P3", "holding_cost"]
