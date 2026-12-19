# 第 5 步：MRP 净需求引擎 —— 完美信息基准
# 产出：fact_mrp_plan（96 物料 × 52 周，plan_type='PERFECT'）+ mrp_report.txt
# 改进点：FG 列表与 FG→item_id 映射从 dim_material 读取；预留 plan_type 列供第 6 步滚动仿真追加；期初库存落库为 init_onhand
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

PLAN_TYPE = "PERFECT"      # 本表同时承载第 6 步的 FORECAST 计划，靠此列区分
TEST_START = "2017W01"     # 与第 3/4 步预测测试期一致

# ---------- 1. 主数据 ----------
mat = pd.read_sql(text("""SELECT material_code, item_type, lead_time_days, moq, unit_cost
                          FROM dim_material ORDER BY material_code"""), eng)
bom = pd.read_sql(text("""SELECT parent_code, child_code, qty_per, scrap_rate
                          FROM dim_bom"""), eng)
bom["gross_per"] = bom.qty_per * (1 + bom.scrap_rate)
dem = pd.read_sql(text("""SELECT week_id, item_id, SUM(qty) qty
    FROM fact_demand_weekly WHERE week_id >= :w
    GROUP BY week_id, item_id"""), eng, params=dict(w=TEST_START))
weeks = sorted(dem.week_id.unique()); n_w = len(weeks)

# 成品列表与 FG→item_id 映射来自主数据，不硬编码 50 个编号
fgs = mat.loc[mat.item_type == "FG", "material_code"].tolist()
fg_item = {c: int(c.split("-")[1]) for c in fgs}     # FG-001 → item_id 1
rms  = mat.loc[mat.item_type == "RM", "material_code"].tolist()
assert set(fgs) == set(bom.parent_code), "dim_bom 父项与成品目录不一致"

lead_w = {m.material_code: max(1, int(np.ceil(m.lead_time_days / 7)))
          for m in mat.itertuples()}
moq  = dict(zip(mat.material_code, mat.moq.astype(int)))
cost = dict(zip(mat.material_code, mat.unit_cost))
say(f"[1] 需求 {n_w} 周 × {len(fgs)} 成品 | BOM {len(bom)} 行 | 物料 {len(mat)} 种（RM {len(rms)}）")

# ---------- 2. 需求矩阵 ----------
D = np.zeros((n_w, len(fgs)))
for i, c in enumerate(fgs):
    s = dem[dem.item_id == fg_item[c]].set_index("week_id").qty
    D[:, i] = s.reindex(weeks).fillna(0).values
assert len(dem) == n_w * len(fgs), "需求表不是 周×成品 的完整网格"
say(f"[2] {TEST_START[:4]} 需求合计 {D.sum():,.0f} 台")

# ---------- 3. MRP 核心 ----------
def mrp(gross, lead, moq_, n):
    """POH/NR/POR/POREL；期初库存 = 第一个提前期内的需求量（保证启动期不需要提前下单）"""
    poh = np.zeros(n); nr = np.zeros(n); por = np.zeros(n); porl = np.zeros(n)
    onhand = gross[:lead].sum()
    init = onhand
    for t in range(n):
        before = onhand - gross[t]
        nr[t] = max(0.0, -before)
        q = np.ceil(nr[t] / moq_) * moq_ if nr[t] > 0 else 0.0
        por[t] = q
        poh[t] = before + q
        onhand = poh[t]
        if t - lead >= 0:
            porl[t - lead] = q          # 倒推：第 t 周到货 → 第 t-lead 周下单
    return poh, nr, por, porl, init

POH, NR, POR, PORL, INIT = {}, {}, {}, {}, {}
for i, c in enumerate(fgs):
    POH[c], NR[c], POR[c], PORL[c], INIT[c] = mrp(D[:, i], lead_w[c], moq[c], n_w)

# ---------- 4. 物料层 BOM 展开 ----------
ridx = {c: i for i, c in enumerate(rms)}
G = np.zeros((n_w, len(rms)))
for r in bom.itertuples():
    G[:, ridx[r.child_code]] += PORL[r.parent_code] * r.gross_per   # 物料按成品「开工周」到货
for j, c in enumerate(rms):
    POH[c], NR[c], POR[c], PORL[c], INIT[c] = mrp(G[:, j], lead_w[c], moq[c], n_w)

# ---------- 5. 落库 ----------
def rows_for(codes, gmat, typ):
    out = []
    for i, c in enumerate(codes):
        for t in range(n_w):
            out.append(dict(plan_type=PLAN_TYPE, material_code=c, item_type=typ, week_id=weeks[t],
                gross_req=gmat[t, i], init_onhand=INIT[c], on_hand_end=POH[c][t], net_req=NR[c][t],
                planned_receipt=POR[c][t], planned_release=PORL[c][t],
                release_week=weeks[t-lead_w[c]] if t >= lead_w[c] else "期初前",
                lead_weeks=lead_w[c], moq=moq[c]))
    return out
plan = pd.DataFrame(rows_for(fgs, D, "FG") + rows_for(rms, G, "RM"))
plan.to_sql("fact_mrp_plan", eng, index=False, if_exists="replace", chunksize=50_000)
say(f"[4] fact_mrp_plan: {len(plan):,} 行 = ({len(fgs)}+{len(rms)}) × {n_w}")

# ---------- 6. 校验 ----------
allpoh = np.concatenate([POH[c] for c in fgs + rms])
say("[5] 校验")
say(f"    POH 最小值 {allpoh.min():.6f} → {'从不为负 ✅' if allpoh.min() > -1e-9 else '负库存 ❌'}")
ok1 = all(np.allclose(PORL[c][:-lead_w[c]], POR[c][lead_w[c]:]) for c in fgs + rms)
say(f"    提前期偏移 POREL[t]=POR[t+lead]: {ok1}")
ok2 = all(np.allclose(POR[c][POR[c] > 0] % moq[c], 0) for c in fgs + rms)
say(f"    计划到货为 MOQ 整数倍: {ok2}")
bsum = sum(PORL[c].sum() * bom.loc[bom.parent_code == c, "gross_per"].sum() for c in fgs)
say(f"    物料毛需求 {G.sum():,.0f} == BOM 展开 {bsum:,.0f} → {abs(G.sum()-bsum)<1e-6}")
# 库存流水守恒：期末库存 = 期初 + 累计到货 − 累计消耗（逐物料检查）
ok3 = all(np.allclose(POH[c][-1], INIT[c] + POR[c].sum() - g[:, i].sum())
          for g, codes in ((D, fgs), (G, rms)) for i, c in enumerate(codes))
say(f"    库存守恒 期末 = 期初 + 到货 − 消耗: {ok3}")

# ---------- 7. 基准指标 ----------
say(f"[6] 完美信息 + 零安全库存的基准（plan_type={PLAN_TYPE}）")
for lbl, codes, gmat in [("成品", fgs, D), ("物料", rms, G)]:
    unit = sum(POH[c].mean() for c in codes)
    val  = sum(POH[c].mean() * cost[c] for c in codes)
    nord = sum(int((POR[c] > 0).sum()) for c in codes)
    say(f"    {lbl}: 平均库存 {unit:,.0f} 单位 | 资金占用 {val:,.0f} 元 | 下单 {nord:,} 次")
    bw = [POR[c].var()/gmat[:, i].var() for i, c in enumerate(codes)
          if gmat[:, i].var() > 1e-9 and POR[c].var() > 0]
    say(f"        牛鞭效应（订单方差/需求方差）中位数 {np.median(bw):.3f}")
(PROC / "mrp_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'mrp_report.txt'}")
