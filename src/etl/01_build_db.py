# 第 1 步：数据体检 → 建库 → 日需求入库 → 周聚合 → 自洽性校验
from pathlib import Path
import os
import yaml
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]
cfg = yaml.safe_load(open(ROOT / "config/config.yaml", encoding="utf-8"))
PROC = ROOT / cfg["paths"]["processed_dir"]
PROC.mkdir(parents=True, exist_ok=True)
LOG = []

def say(s=""):
    print(s)
    LOG.append(str(s))

# --- 0. 数据文件 ---
csv = ROOT / cfg["paths"]["store_item_csv"]
if not csv.exists():
    raise SystemExit(f"[X] 找不到 {csv}，先下载 train.csv 放到该路径")
say(f"[0] {csv.name}  {csv.stat().st_size/1e6:.1f} MB")

# --- 1. 数据库（环境变量优先，SQLite 兜底）---
url = os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"])
if url.startswith("mysql"):
    head, tail = url.rsplit("/", 1)
    with create_engine(head).connect() as c:
        c.execute(text(f"CREATE DATABASE IF NOT EXISTS {tail.split('?')[0]} "
                       "CHARACTER SET utf8mb4"))
eng = create_engine(url, echo=False)
say(f"[1] 数据库: {url.split('://')[0]}")

# --- 2. 日销量体检 ---
df = pd.read_csv(csv, parse_dates=["date"])
df.columns = ["date", "store_id", "item_id", "qty"]
n_days = (df.date.max() - df.date.min()).days + 1
n_item, n_store = df.item_id.nunique(), df.store_id.nunique()
say(f"[2] {len(df):,} 行 | {df.date.min().date()} → {df.date.max().date()} | {n_days} 天")
say(f"    item {n_item} | store {n_store} | 缺失 {int(df.isna().sum().sum())} | "
    f"零销量 {(df.qty==0).mean()*100:.1f}%")
say(f"    qty: min {df.qty.min()} max {df.qty.max()} mean {df.qty.mean():.1f}")
say(f"    网格完整性: 期望 {n_days*n_item*n_store:,} 实际 {len(df):,} → "
    f"{'一致' if len(df)==n_days*n_item*n_store else '不一致'}")

# --- 3. 日表入库 ---
df.to_sql("fact_demand_daily", eng, index=False, if_exists="replace", chunksize=50_000)
say(f"[3] fact_demand_daily: {len(df):,} 行")

# --- 4. 周聚合（ISO 周，周一起点，跨库通用）---
iso = df.date.dt.isocalendar()
df["week_id"] = iso["year"].astype(str) + "W" + iso["week"].astype(str).str.zfill(2)
df["week_start"] = df.date.dt.to_period("W-SUN").dt.start_time
wk = (df.groupby(["week_id", "week_start", "store_id", "item_id"], as_index=False)["qty"]
        .sum()[["week_id", "week_start", "store_id", "item_id", "qty"]])
wk.to_sql("fact_demand_weekly", eng, index=False, if_exists="replace", chunksize=50_000)
say(f"[4] fact_demand_weekly: {len(wk):,} 行")

# --- 5. 校验 ---
d_sum, w_sum = int(df.qty.sum()), int(wk.qty.sum())
gb = wk.groupby(["store_id", "item_id"])   # 先拿到 GroupBy 对象
g = gb.size()                              # 再拿每序列长度
say(f"[5] 周合计=日合计: {d_sum == w_sum} ({d_sum:,})")
say(f"    周数 {wk.week_id.nunique()} | 序列数 {gb.ngroups} | "
    f"每序列周数唯一值 {g.nunique()} 个 (长度 {g.iloc[0]})")
say(f"    week_start 全为周一: {bool((wk.week_start.dt.day_of_week == 0).all())}")
say(f"    主键唯一: {not wk.duplicated(['week_id','store_id','item_id']).any()}")


# --- 6. 两个信号 ---
say("[6] 年度日均销量:")
say(df.groupby(df.date.dt.year).qty.mean().round(2).to_string())
say("[7] 周内日均销量 (0=周一):")
say(df.groupby(df.date.dt.day_of_week).qty.mean().round(2).to_string())
(PROC / "data_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'data_report.txt'}")
