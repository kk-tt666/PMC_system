# 第 4 步：预测精化 —— 3 个新方法 + 选型规则
# 产出：新方法追加进 fact_forecast_weekly（共 182,000 行 = 7 方法 × 52 周 × 500 序列）
# trend 由第 3 步写入，本步只计算（供 ensemble 使用）不入库，避免重复写入撞唯一键
from pathlib import Path
import os
import numpy as np
import pandas as pd
import yaml
from sqlalchemy import bindparam, create_engine, text

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "config/config.yaml", encoding="utf-8"))
PROC = ROOT / cfg["paths"]["processed_dir"]
url = os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"])
eng = create_engine(url, echo=False)
LOG = []
def say(s=""):
    print(s); LOG.append(str(s))

TEST_START, W_REG = "2017W01", 104
raw = pd.read_sql(text("SELECT week_id, store_id, item_id, qty FROM fact_demand_weekly"), eng)
raw = raw[raw.week_id >= "2013W02"].copy()
raw["series_id"] = raw.store_id.astype(str).str.zfill(2) + "-" + raw.item_id.astype(str).str.zfill(2)
wide = raw.pivot(index="week_id", columns="series_id", values="qty").sort_index()
weeks, n_weeks, n_series = list(wide.index), len(wide.index), wide.shape[1]
p0, y = weeks.index(TEST_START), wide.values.astype(float)
wof = lambda i: int(weeks[i].split("W")[1]) - 1        # 周序号 0..52
say(f"[1] 建模视图 {n_weeks} 周 × {n_series} 序列 | 测试 {n_weeks-p0} 周")

# ---------- 全局季节指数：池化 500 序列，按周序号估计 ----------
tot = y[:p0].sum(axis=1)
wofs_tr = np.array([wof(i) for i in range(p0)])
idx = np.array([tot[wofs_tr == k].mean() if (wofs_tr == k).any() else np.nan
                for k in range(53)])
idx = np.where(np.isnan(idx), np.nanmean(idx), idx)
idx = np.array([(idx[k-1] + idx[k] + idx[(k+1) % 53]) / 3 for k in range(53)])  # 环形平滑
idx = idx / idx.mean()
say(f"[2] 全局季节指数: 最低 {idx.min():.3f}（第{idx.argmin()+1}周）| "
    f"最高 {idx.max():.3f}（第{idx.argmax()+1}周）| 振幅 {(idx.max()-idx.min()):.3f}")

t = np.arange(n_weeks)
X = np.column_stack([np.ones(n_weeks), t,
                     np.sin(2*np.pi*t/52.18), np.cos(2*np.pi*t/52.18),
                     np.sin(4*np.pi*t/52.18), np.cos(4*np.pi*t/52.18)])

# ---------- 滚动预测 ----------
new = ["snaive_drift", "pooled", "ensemble"]                       # 需入库的方法
pred = {m: np.full((n_weeks - p0, n_series), np.nan) for m in new + ["trend"]}   # trend 仍要算给 ensemble
for p in range(p0, n_weeks):
    r, k = p - p0, min(W_REG, p)
    beta, *_ = np.linalg.lstsq(X[p-k:p], y[p-k:p], rcond=None)
    pred["trend"][r] = X[p] @ beta
    fac = y[p-52:p].mean(axis=0) / y[p-104:p-52].mean(axis=0)     # 每序列同比系数
    pred["snaive_drift"][r] = y[p-52] * fac
    wk = np.array([wof(i) for i in range(p-k, p)])
    ys = y[p-k:p] / idx[wk][:, None]                              # 去季节
    b2, *_ = np.linalg.lstsq(np.column_stack([np.ones(k), np.arange(p-k, p)]), ys, rcond=None)
    pred["pooled"][r] = (b2[0] + b2[1] * p) * idx[wof(p)]
    pred["ensemble"][r] = (pred["trend"][r] + pred["pooled"][r]) / 2
for m in new:
    pred[m] = np.clip(pred[m], 0, None)

# ---------- 评估（含第 3 步的 4 个旧方法，一起排名）----------
actual = y[p0:]
def wape(a): return float(np.abs(a - actual).sum() / actual.sum())
def bias(a):  return float((a.sum() - actual.sum()) / actual.sum())
def mae(a):   return float(np.abs(a - actual).mean())

old = pd.read_sql(text("""SELECT method, SUM(ABS(yhat-y_true))/SUM(y_true) wape,
    SUM(yhat)/SUM(y_true)-1 bias FROM fact_forecast_weekly GROUP BY method"""), eng)
say(f"[3] 全部方法排名（按 WAPE）")
say(f"    {'方法':<12}{'WAPE':>9}{'bias':>10}{'|bias|<2%':>10}")
rows = [(m, float(r.wape), float(r.bias)) for m, r in
        old.set_index("method").iterrows()] + \
       [(m, wape(pred[m]), bias(pred[m])) for m in new]
for m, w, b in sorted(rows, key=lambda x: x[1]):
    say(f"    {m:<12}{w:>9.4f}{b:>10.3f}{'✅' if abs(b) < 0.02 else '✗':>9}")
ok = [r for r in rows if abs(r[2]) < 0.02]
win = min(ok, key=lambda r: r[1])[0] if ok else min(rows, key=lambda r: r[1])[0]
say(f"[4] 选型规则: |bias|<2% 里选 WAPE 最低 → **{win}** "
    f"(WAPE {dict((m,w) for m,w,_ in rows)[win]:.4f}, "
    f"bias {dict((m,b) for m,_,b in rows)[win]:+.3f})")

# ---------- 入库（追加 4 个方法）----------
act_long = (pd.DataFrame(actual, columns=wide.columns).assign(week_id=weeks[p0:])
            .melt(id_vars="week_id", var_name="series_id", value_name="y_true"))
fc = pd.concat([pd.DataFrame(pred[m], columns=wide.columns).assign(week_id=weeks[p0:])
                .melt(id_vars="week_id", var_name="series_id", value_name="yhat")
                .assign(method=m) for m in new], ignore_index=True)
fc = fc.merge(act_long, on=["week_id", "series_id"])
fc[["store_id", "item_id"]] = fc.series_id.str.split("-", expand=True).astype(int)
fc = fc[["week_id", "store_id", "item_id", "method", "yhat", "y_true"]]
# 先删本步方法的旧行再追加：脚本可重复运行，不会撞唯一键 u_forecast
with eng.begin() as c:
    c.execute(text("DELETE FROM fact_forecast_weekly WHERE method IN :ms")
              .bindparams(bindparam("ms", expanding=True)), dict(ms=new))
fc.to_sql("fact_forecast_weekly", eng, index=False, if_exists="append", chunksize=20_000)
say(f"[5] fact_forecast_weekly 累计 {pd.read_sql(text('SELECT COUNT(*) n FROM fact_forecast_weekly'), eng).iloc[0,0]:,} 行")

(PROC / "forecast_refine_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'forecast_refine_report.txt'}")
