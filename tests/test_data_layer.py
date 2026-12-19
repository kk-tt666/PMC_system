import os, yaml, pytest, pandas as pd
from sqlalchemy import create_engine, text

cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
eng = create_engine(os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"]))
q = lambda s: pd.read_sql(text(s), eng)

def test_fingerprint():
    d = q("SELECT COUNT(*) n, SUM(qty) s FROM fact_demand_daily").iloc[0]
    w = q("SELECT COUNT(*) n, SUM(qty) s FROM fact_demand_weekly").iloc[0]
    assert (int(d.n), int(d.s)) == (913_000, 47_704_512)   # 数字指纹
    assert (int(w.n), int(w.s)) == (130_500, 47_704_512)   # 周合计=日合计
    assert int(d.s) == int(w.s)

def test_week_alignment():
    assert q("SELECT COUNT(*) n FROM fact_demand_weekly "
             "WHERE WEEKDAY(week_start) <> 0").iloc[0, 0] == 0
    assert int(q("SELECT COUNT(DISTINCT week_id) n FROM fact_demand_weekly").iloc[0, 0]) == 261
    assert int(q("SELECT COUNT(*) n FROM (SELECT 1 FROM fact_demand_weekly "
                "GROUP BY store_id, item_id) t").iloc[0, 0]) == 500
