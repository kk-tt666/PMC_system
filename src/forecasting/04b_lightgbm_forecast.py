# 第 4b 步：LightGBM 预测 —— 与第 3/4 步的 7 个方法同台排名
# 滚动原点：每周一用截至上周的数据重新训练，预测本周 500 个序列；特征只含 t 之前的信息
# 特征：滞后 1–8 周、去年同期、滚动均值/标准差（4/12 周）、周序号 sin/cos、时间趋势、门店与商品编号
# 产出：fact_forecast_weekly 追加 method='lgbm'（26,000 行，累计 208,000）+ lightgbm_report.txt
from pathlib import Path
import os
import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb
from numpy.lib.stride_tricks import sliding_window_view
from sqlalchemy import bindparam, create_engine, text

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "config/config.yaml", encoding="utf-8"))
PROC = ROOT / cfg["paths"]["processed_dir"]
url = os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"])
eng = create_engine(url, echo=False)
LOG = []
def say(s=""):
    print(s); LOG.append(str(s))

TEST_START, MIN_HIST, SEED = "2017W01", 52, cfg["seed"]
METHOD = "lgbm"

# ---------- 1. 建模视图（与第 3/4 步相同）----------
raw = pd.read_sql(text("SELECT week_id, store_id, item_id, qty FROM fact_demand_weekly"), eng)
raw = raw[raw.week_id >= "2013W02"].copy()
raw["series_id"] = raw.store_id.astype(str).str.zfill(2) + "-" + raw.item_id.astype(str).str.zfill(2)
wide = raw.pivot(index="week_id", columns="series_id", values="qty").sort_index()
weeks, n_weeks, n_series = list(wide.index), len(wide.index), wide.shape[1]
p0, y = weeks.index(TEST_START), wide.values.astype(float)
wof = np.array([int(w.split("W")[1]) - 1 for w in weeks])
store = np.array([int(c.split("-")[0]) for c in wide.columns], dtype=float)
item  = np.array([int(c.split("-")[1]) for c in wide.columns], dtype=float)
say(f"[1] 建模视图 {n_weeks} 周 × {n_series} 序列 | 测试 {n_weeks - p0} 周 | 训练起点 {weeks[MIN_HIST]}")

# ---------- 2. 特征（全部用历史切片向量化构造，绝对不含当周实际值）----------
def roll(k, f):
    out = np.full_like(y, np.nan)
    out[k-1:] = f(sliding_window_view(y, k, axis=0), axis=-1)   # 第 w 个窗口 = 以 w 结尾的 k 周
    return out
t = np.arange(n_weeks, dtype=float)[:, None] * np.ones((1, n_series))
feats, names = [], []
for k in [1, 2, 3, 4, 5, 6, 7, 8, 52]:
    lag = np.full_like(y, np.nan); lag[k:] = y[:-k]
    feats.append(lag); names.append(f"lag{k}")
for k in [4, 12]:
    feats.append(roll(k, np.mean));  names.append(f"mean{k}")
    feats.append(roll(k, np.std));   names.append(f"std{k}")
feats += [np.sin(2*np.pi*wof/52.18)[:, None] * np.ones((1, n_series)),
          np.cos(2*np.pi*wof/52.18)[:, None] * np.ones((1, n_series)), t,
          np.ones((n_weeks, 1)) * store[None, :], np.ones((n_weeks, 1)) * item[None, :]]
names += ["sin_wof", "cos_wof", "t", "store", "item"]
X = np.stack(feats, axis=-1).astype(np.float32)                   # (周, 序列, 特征)
assert not np.isnan(X[MIN_HIST:]).any(), "训练区间特征存在缺失"

# ---------- 3. 滚动原点训练 + 预测 ----------
params = dict(objective="regression", n_estimators=300, learning_rate=0.05, num_leaves=31,
              min_child_samples=50, subsample=0.9, subsample_freq=1, colsample_bytree=0.9,
              random_state=SEED, n_jobs=4, verbose=-1)
pred = np.full((n_weeks - p0, n_series), np.nan)
for p in range(p0, n_weeks):
    m = lgb.LGBMRegressor(**params)
    m.fit(X[MIN_HIST:p].reshape(-1, X.shape[-1]), y[MIN_HIST:p].ravel())
    pred[p - p0] = m.predict(X[p])
pred = np.clip(pred, 0, None)
imp = pd.Series(m.feature_importances_, index=names).sort_values(ascending=False)
say(f"[2] 训练 {n_weeks - p0} 个原点 × {X[MIN_HIST:p0].shape[0]*n_series:,} 行/模型 | 特征 {len(names)} 个")
say("    最终模型特征重要度 Top5: " + ", ".join(f"{k}({v})" for k, v in imp.head(5).items()))

# ---------- 4. 评估：与库中 7 个方法一起排名 ----------
actual = y[p0:]
wape = float(np.abs(pred - actual).sum() / actual.sum())
bias = float((pred.sum() - actual.sum()) / actual.sum())
old = pd.read_sql(text("""SELECT method, SUM(ABS(yhat-y_true))/SUM(y_true) wape,
    SUM(yhat)/SUM(y_true)-1 bias FROM fact_forecast_weekly
    WHERE method <> :m GROUP BY method"""), eng, params=dict(m=METHOD))
rows = [(r.method, float(r.wape), float(r.bias)) for r in old.itertuples()] + [(METHOD, wape, bias)]
say(f"[3] 全部方法排名（按 WAPE）")
say(f"    {'方法':<12}{'WAPE':>9}{'bias':>10}{'|bias|<2%':>10}")
for m_, w, b in sorted(rows, key=lambda x: x[1]):
    say(f"    {m_:<12}{w:>9.4f}{b:>10.3f}{'✅' if abs(b) < 0.02 else '✗':>9}")
ok = [r for r in rows if abs(r[2]) < 0.02]
win = min(ok, key=lambda r: r[1])[0]
say(f"[4] 选型规则 |bias|<2% 内 WAPE 最低 → {win}")

# ---------- 5. 入库（先删本方法旧行再追加，可重复运行）----------
act_long = (pd.DataFrame(actual, columns=wide.columns).assign(week_id=weeks[p0:])
            .melt(id_vars="week_id", var_name="series_id", value_name="y_true"))
fc = (pd.DataFrame(pred, columns=wide.columns).assign(week_id=weeks[p0:])
      .melt(id_vars="week_id", var_name="series_id", value_name="yhat").assign(method=METHOD)
      .merge(act_long, on=["week_id", "series_id"]))
fc[["store_id", "item_id"]] = fc.series_id.str.split("-", expand=True).astype(int)
fc = fc[["week_id", "store_id", "item_id", "method", "yhat", "y_true"]]
with eng.begin() as c:
    c.execute(text("DELETE FROM fact_forecast_weekly WHERE method = :m"), dict(m=METHOD))
fc.to_sql("fact_forecast_weekly", eng, index=False, if_exists="append", chunksize=20_000)
n = pd.read_sql(text("SELECT COUNT(*) n FROM fact_forecast_weekly"), eng).iloc[0, 0]
say(f"[5] fact_forecast_weekly 累计 {int(n):,} 行")
(PROC / "lightgbm_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'lightgbm_report.txt'}")
