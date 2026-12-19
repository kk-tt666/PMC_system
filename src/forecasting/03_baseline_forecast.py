# 第 3 步：需求预测基线 —— 4 方法 × 500 序列 × 52 周滚动原点
# 产出：fact_forecast_weekly（长表，104,000 行）+ forecast_report.txt
from pathlib import Path
import os
import numpy as np
import pandas as pd
import yaml
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "config/config.yaml", encoding="utf-8"))
PROC = ROOT / cfg["paths"]["processed_dir"]
url = os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"])
eng = create_engine(url, echo=False)
LOG = []
def say(s=""):
    print(s); LOG.append(str(s))

TEST_START = "2017W01"
W_REG = 104          # 回归窗口：2 个年度周期

# ---------- 1. 建模视图：2013W02 起（剔除残缺的 2013W01）----------
raw = pd.read_sql(text("SELECT week_id, store_id, item_id, qty FROM fact_demand_weekly"), eng)
raw = raw[raw.week_id >= "2013W02"].copy()
raw["series_id"] = (raw.store_id.astype(str).str.zfill(2) + "-"
                    + raw.item_id.astype(str).str.zfill(2))
wide = raw.pivot(index="week_id", columns="series_id", values="qty").sort_index()
weeks, n_weeks, n_series = list(wide.index), len(wide.index), wide.shape[1]
p0 = weeks.index(TEST_START)
say(f"[1] 建模视图: {n_weeks} 周 × {n_series} 序列 | 训练 {p0} 周 | 测试 {n_weeks-p0} 周")
say(f"    缺失 {int(wide.isna().sum().sum())} 个 | 每序列周数唯一值 {wide.notna().sum().nunique()}")

y = wide.values.astype(float)
t = np.arange(n_weeks)
X = np.column_stack([np.ones(n_weeks), t,
                     np.sin(2*np.pi*t/52.18), np.cos(2*np.pi*t/52.18),
                     np.sin(4*np.pi*t/52.18), np.cos(4*np.pi*t/52.18)])

# ---------- 2. 滚动原点预测（严格只用 t 之前的数据）----------
methods = ["naive", "snaive", "ma4", "trend"]
pred = {m: np.full((n_weeks - p0, n_series), np.nan) for m in methods}
for p in range(p0, n_weeks):
    r = p - p0
    pred["naive"][r] = y[p-1]
    pred["snaive"][r] = y[p-52]
    pred["ma4"][r] = y[p-4:p].mean(axis=0)
    k = min(W_REG, p)                                   # 回归窗口
    beta, *_ = np.linalg.lstsq(X[p-k:p], y[p-k:p], rcond=None)
    pred["trend"][r] = X[p] @ beta
for m in methods:
    pred[m] = np.clip(pred[m], 0, None)                 # 负预测截为 0

# ---------- 3. 评估 ----------
actual = y[p0:]
def wape(a): return float(np.abs(a - actual).sum() / actual.sum())
def bias(a):  return float((a.sum() - actual.sum()) / actual.sum())
def mae(a):   return float(np.abs(a - actual).mean())
say(f"[2] 测试集 {actual.shape[0]} 周 × {n_series} 序列 | 总需求 {actual.sum():,.0f} 台")
say(f"    {'方法':<8}{'WAPE':>9}{'MAE':>9}{'bias':>10}")
for m in methods:
    say(f"    {m:<8}{wape(pred[m]):>9.4f}{mae(pred[m]):>9.2f}{bias(pred[m]):>10.3f}")

err_na = np.abs(pred["naive"] - actual).sum(axis=0)
err_tr = np.abs(pred["trend"] - actual).sum(axis=0)
say(f"[3] trend 优于 naive 的序列占比: {(err_tr < err_na).mean()*100:.1f}%")
say(f"    序列级 WAPE 中位数: naive {np.median(err_na/actual.sum(axis=0)):.3f} | "
    f"trend {np.median(err_tr/actual.sum(axis=0)):.3f}")

# ---------- 4. 入库 ----------
act_long = (pd.DataFrame(actual, columns=wide.columns).assign(week_id=weeks[p0:])
            .melt(id_vars="week_id", var_name="series_id", value_name="y_true"))
fc = pd.concat([
    pd.DataFrame(pred[m], columns=wide.columns).assign(week_id=weeks[p0:])
      .melt(id_vars="week_id", var_name="series_id", value_name="yhat").assign(method=m)
    for m in methods], ignore_index=True).merge(act_long, on=["week_id", "series_id"])
fc[["store_id", "item_id"]] = fc.series_id.str.split("-", expand=True).astype(int)
fc = fc[["week_id", "store_id", "item_id", "method", "yhat", "y_true"]]
fc.to_sql("fact_forecast_weekly", eng, index=False, if_exists="replace", chunksize=20_000)
# replace 是删表重建，唯一键会一起丢失，每次重建后补回（已存在则跳过）
# TEXT 列不能做唯一键（MySQL 1170），所以同时把两个键列改成 VARCHAR
with eng.begin() as c:
    c.execute(text("ALTER TABLE fact_forecast_weekly "
                   "MODIFY week_id VARCHAR(8) NOT NULL, MODIFY method VARCHAR(16) NOT NULL"))
    has = c.execute(text("""SELECT COUNT(*) FROM information_schema.STATISTICS
        WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'fact_forecast_weekly'
          AND INDEX_NAME = 'u_forecast'""")).scalar()
    if not has:
        c.execute(text("ALTER TABLE fact_forecast_weekly ADD UNIQUE KEY u_forecast "
                       "(week_id, store_id, item_id, method)"))
say(f"[4] fact_forecast_weekly: {len(fc):,} 行 = 4 × {n_weeks-p0} × {n_series}")

(PROC / "forecast_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'forecast_report.txt'}")
