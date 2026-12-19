import os
import numpy as np
import pandas as pd
import yaml
from sqlalchemy import create_engine, text

cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
eng = create_engine(os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"]))

def test_shape():
    # 8 方法 × 52 周 × 500 序列（trend 只由第 3 步写入一次；lgbm 由 4b 追加）
    n = pd.read_sql(text("SELECT COUNT(*) n FROM fact_forecast_weekly"), eng).iloc[0, 0]
    assert int(n) == 208_000

def test_no_duplicate_forecasts():
    d = pd.read_sql(text("""SELECT COUNT(*) n FROM (
        SELECT week_id, store_id, item_id, method FROM fact_forecast_weekly
        GROUP BY 1,2,3,4 HAVING COUNT(*) > 1) t"""), eng).iloc[0, 0]
    assert int(d) == 0

def test_no_lookahead():
    """naive 在第一个测试周的预测，必须等于上一周的实际值"""
    f = pd.read_sql(text("""
        SELECT f.yhat, w.qty FROM fact_forecast_weekly f
        JOIN fact_demand_weekly w
          ON w.store_id = f.store_id AND w.item_id = f.item_id
        WHERE f.week_id = '2017W01' AND f.method = 'naive'
          AND w.week_id = '2016W52'"""), eng)
    assert len(f) == 500 and np.allclose(f.yhat, f.qty)

def test_no_negative_no_nan():
    d = pd.read_sql(text("SELECT MIN(yhat) lo, SUM(yhat IS NULL) nul "
                         "FROM fact_forecast_weekly"), eng).iloc[0]
    assert float(d.lo) >= 0 and int(d.nul) == 0
