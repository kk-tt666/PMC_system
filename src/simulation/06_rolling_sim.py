# 第 6 步：周滚动仿真 —— 预测驱动的 MRP vs 完美信息基准
# 闭环：每周一用 pooled 重算未来 7 周预测 → 成品层净需求（含在制）→ BOM 展开物料毛需求
#       → 物料净需求（含在途）→ 下达本周该下的单（提前期倒推）→ 执行：到货、齐套领料、发货、记缺货
# 策略：P3 零安全库存（逐批补货） / P4 动态安全库存（成品层 SS = z × 近 52 周 1 周预测误差 σ；
#       物料层 SS = z × "L 周前计划毛需求 vs 实际需求" 的滚动误差 σ）
# 产出：fact_sim_ledger（policy × 96 物料 × 52 周）、fact_sim_kpi（policy × 指标）、sim_report.txt
from collections import deque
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

TEST_START, H_REG = "2017W01", 104
H_FC = 7              # 预测视界 = 最大物料提前期 5 + 成品提前期 1 + 1
CSL_Z = 1.645         # P4 目标周期服务水平 95% 对应的 z
HOLD_RATE = 0.20      # 年持有费率（方案 3.6）
SS_WIN = 52           # 动态安全库存的误差窗口（周）
WARMUP = 5            # 最大物料提前期；KPI 稳态口径剔除前 WARMUP 周（与基准口径一致）
POLICIES = ["P3", "P4"]

# ---------- 1. 主数据与需求矩阵 ----------
mat = pd.read_sql(text("""SELECT material_code, item_type, lead_time_days, moq, unit_cost
                          FROM dim_material ORDER BY material_code"""), eng)
bom = pd.read_sql(text("SELECT parent_code, child_code, qty_per, scrap_rate FROM dim_bom"), eng)
bom["gross_per"] = bom.qty_per * (1 + bom.scrap_rate)
raw = pd.read_sql(text("SELECT week_id, store_id, item_id, qty FROM fact_demand_weekly"), eng)
raw = raw[raw.week_id >= "2013W02"].copy()
raw["series_id"] = raw.store_id.astype(str).str.zfill(2) + "-" + raw.item_id.astype(str).str.zfill(2)
wide = raw.pivot(index="week_id", columns="series_id", values="qty").sort_index()
weeks, n_weeks, n_series = list(wide.index), len(wide.index), wide.shape[1]
p0, y = weeks.index(TEST_START), wide.values.astype(float)
n_w = n_weeks - p0

fgs = mat.loc[mat.item_type == "FG", "material_code"].tolist()
rms = mat.loc[mat.item_type == "RM", "material_code"].tolist()
fg_item = {c: int(c.split("-")[1]) for c in fgs}
lead_w = {m.material_code: max(1, int(np.ceil(m.lead_time_days / 7))) for m in mat.itertuples()}
moq  = dict(zip(mat.material_code, mat.moq.astype(int)))
cost = dict(zip(mat.material_code, mat.unit_cost))
price = pd.read_sql(text("SELECT material_code, price FROM dim_material WHERE item_type='FG'"), eng)
margin = {r.material_code: r.price - cost[r.material_code] for r in price.itertuples()}   # 单件毛利 = 售价 − 成本
ridx = {c: i for i, c in enumerate(rms)}
B = np.zeros((len(fgs), len(rms)))                 # 成品 → 物料 单位用量矩阵（含损耗）
for r in bom.itertuples():
    B[fgs.index(r.parent_code), ridx[r.child_code]] += r.gross_per
# 序列 → 成品 聚合矩阵
item_of_series = np.array([int(c.split("-")[1]) for c in wide.columns])
M = np.zeros((n_series, len(fgs)))
M[np.arange(n_series), item_of_series - 1] = 1.0
D = y[p0:] @ M                                     # 真实周需求（周 × 成品）
say(f"[1] 测试期 {n_w} 周 | 成品 {len(fgs)} | 物料 {len(rms)} | 真实需求 {D.sum():,.0f} 台")

# ---------- 2. 滚动预测（pooled，严格只用 t 之前的数据）----------
wof_abs = lambda i: (int(weeks[min(i, n_weeks - 1)].split("W")[1]) - 1 + max(0, i - n_weeks + 1)) % 53
tot = y[:p0].sum(axis=1)
wofs_tr = np.array([wof_abs(i) for i in range(p0)])
idx = np.array([tot[wofs_tr == k].mean() if (wofs_tr == k).any() else np.nan for k in range(53)])
idx = np.where(np.isnan(idx), np.nanmean(idx), idx)
idx = np.array([(idx[k-1] + idx[k] + idx[(k+1) % 53]) / 3 for k in range(53)])
idx = idx / idx.mean()

def pooled_beta(p):
    """第 p 周做原点：去季节后在最近 H_REG 周上做线性回归，返回斜率截距 (2 × 500)"""
    k = min(H_REG, p)
    wk = np.array([wof_abs(i) for i in range(p - k, p)])
    ys = y[p - k:p] / idx[wk][:, None]
    A = np.column_stack([np.ones(k), np.arange(p - k, p)])
    b, *_ = np.linalg.lstsq(A, ys, rcond=None)
    return b

def pooled_fc(p, h):
    b = pooled_beta(p)
    return np.clip((b[0] + b[1] * (p + h)) * idx[wof_abs(p + h)], 0, None)

Fg = np.zeros((n_w, H_FC, len(fgs)))                # 成品层预测：周 × 视界 × 成品
for t in range(n_w):
    b = pooled_beta(p0 + t)
    for h in range(H_FC):
        Fg[t, h] = np.clip((b[0] + b[1] * (p0 + t + h)) * idx[wof_abs(p0 + t + h)], 0, None) @ M
# 与第 4 步入库结果对账：第一周 h=0 的预测必须与 fact_forecast_weekly 的 pooled 完全一致
chk = pd.read_sql(text("""SELECT store_id, item_id, yhat FROM fact_forecast_weekly
    WHERE week_id = :w AND method = 'pooled'"""), eng, params=dict(w=TEST_START))
chk = chk.sort_values(["store_id", "item_id"]).yhat.values
say(f"[2] 预测对账（{TEST_START} 与第 4 步 pooled 一致）: {np.allclose(chk, pooled_fc(p0, 0))}")

# 动态安全库存的初始误差窗口：训练期末 52 周、提前期 1 周的预测误差（h=1，与"本周下达、下周到货"对应）
err0 = {c: deque(maxlen=SS_WIN) for c in fgs}
for p in range(p0 - SS_WIN, p0):
    e = y[p + 1] @ M - pooled_fc(p, 1) @ M
    for i, c in enumerate(fgs):
        err0[c].append(e[i])

# 物料层动态 SS 的冷启动：物料误差窗口未满前，用成品层相对误差 × 物料周均毛需求近似
D_train = y[p0 - SS_WIN:p0].sum(axis=0) @ M                         # 同一窗口的成品需求，用于算相对误差
REL_ERR = float(np.median([np.std(err0[c]) / max(D_train[i], 1e-9) for i, c in enumerate(fgs)]))
# 物料层误差窗口的预热：训练期末 20 个原点，按"L 周前的预测做毛需求"与实际需求比较，避免仿真冷启动
err_m0 = {m: deque(maxlen=SS_WIN) for m in rms}
for w in range(p0 - 26, p0 - 6):
    actual = y[w + 1] @ M @ B                                        # 第 w 周实际需要的物料
    for L in sorted(set(lead_w[m] for m in rms)):
        f = pooled_fc(w - L, L + 1) @ M @ B                           # L 周前对第 w 周的毛需求预测
        for j, m in enumerate(rms):
            if lead_w[m] == L: err_m0[m].append(actual[j] - f[j])
MIN_WIN = 8          # 物料误差窗口至少积累这么多样本后才切换到经验 σ

# ---------- 3. 周滚动仿真 ----------
def simulate(policy):
    fg_on = {c: D[0, i] for i, c in enumerate(fgs)}                 # 期初状态与第 5 步基准一致
    wip   = {c: {} for c in fgs}                                     # 在制：到货周 → 数量
    base = pd.read_sql(text("""SELECT material_code, init_onhand FROM fact_mrp_plan
        WHERE plan_type='PERFECT' AND item_type='RM' AND week_id = :w"""), eng,
        params=dict(w=TEST_START)).set_index("material_code").init_onhand
    mat_on = {m: float(base[m]) for m in rms}
    in_tr  = {m: {} for m in rms}                                    # 在途：到货周 → 数量
    err = {c: deque(err0[c], maxlen=SS_WIN) for c in fgs}
    err_m = {m: deque(err_m0[m], maxlen=SS_WIN) for m in rms}        # 物料层：L 周前计划毛需求 vs 实际
    planL = {m: {} for m in rms}                                     # 下单时记录的 t+L 周计划毛需求
    ss_m = {m: 0.0 for m in rms}
    rows = []
    for t in range(n_w):
        # 3.1 到货：上周下达的在制完工、之前下的采购单到货
        for c in fgs: fg_on[c] += wip[c].pop(t, 0.0)
        for m in rms: mat_on[m] += in_tr[m].pop(t, 0.0)
        fc = Fg[t]
        # 3.2 成品层净需求：库存位置 = 现有 + 在制 − 预测；h<1 的缺口无法行动，只能顺延
        por_fg = np.zeros((H_FC, len(fgs)))
        for i, c in enumerate(fgs):
            ss = 0.0 if policy == "P3" else CSL_Z * float(np.std(err[c], ddof=1))
            pos = fg_on[c]
            for h in range(H_FC):
                pos += wip[c].get(t + h, 0.0) - fc[h, i]
                if pos < ss and h >= 1:
                    por_fg[h, i] = ss - pos; pos = ss
        release_fg = por_fg[1]                                       # 本周下达，下周完工
        # 3.3 物料毛需求：周 w 的物料需求 = 成品在 w 的下达量 × 用量（w=t 用实际下达，之后用计划）
        rel_plan = np.vstack([release_fg[None, :], por_fg[2:], np.zeros((1, len(fgs)))])[:H_FC]
        gross = rel_plan @ B
        # 3.4 物料净需求：库存位置 = 现有 + 在途 − 毛需求；h<lead 的缺口无法行动
        #     P4 在物料层也加动态 SS：σ 取"下单时计划的 t+L 毛需求"与"到货周实际需求"的滚动误差
        order = np.zeros(len(rms))
        for j, m in enumerate(rms):
            L, pos = lead_w[m], mat_on[m]
            if policy == "P4":
                ss_m[m] = (CSL_Z * float(np.std(err_m[m], ddof=1)) if len(err_m[m]) >= MIN_WIN
                           else CSL_Z * REL_ERR * max(gross[L, j], 1e-9))
            for h in range(H_FC):
                pos += in_tr[m].get(t + h, 0.0) - gross[h, j]
                if pos < ss_m[m] and h >= L:
                    q = np.ceil((ss_m[m] - pos) / moq[m]) * moq[m]; pos += q
                    if h == L: order[j] = q                           # 本周下单，t+L 到货
            planL[m][t + L] = gross[L, j]
            if order[j] > 0:
                in_tr[m][t + L] = in_tr[m].get(t + L, 0.0) + order[j]
        # 3.5 齐套领料：按最缺的物料比例裁剪本周下达量，裁掉的部分不补（缺货即失销）
        need = release_fg @ B
        for j, m in enumerate(rms):
            if t in planL[m]: err_m[m].append(need[j] - planL[m].pop(t))
        ratio = min([1.0] + [mat_on[m] / need[j] for j, m in enumerate(rms) if need[j] > 0])
        released = release_fg * ratio
        used = released @ B
        short_mat = need - used
        for j, m in enumerate(rms): mat_on[m] -= used[j]
        for i, c in enumerate(fgs):
            if released[i] > 0: wip[c][t + 1] = wip[c].get(t + 1, 0.0) + released[i]
        # 3.6 发货：真实需求从成品库存扣减，不足记缺货（失销）
        stockout = np.zeros(len(fgs))
        for i, c in enumerate(fgs):
            fg_on[c] -= D[t, i]
            if fg_on[c] < 0: stockout[i] = -fg_on[c]; fg_on[c] = 0.0
        # 3.7 动态 SS：上周一做的 h=1 预测 vs 本周实际，滚动更新误差窗口
        if policy == "P4" and t >= 1:
            e = D[t] - Fg[t - 1, 1]
            for i, c in enumerate(fgs): err[c].append(e[i])
        # 3.8 流水
        for i, c in enumerate(fgs):
            rows.append(dict(policy=policy, item_type="FG", material_code=c, week_id=weeks[p0 + t],
                on_hand=fg_on[c], in_transit=sum(wip[c].values()), gross_req=D[t, i],
                plan_release=release_fg[i], release_qty=released[i], receipt=0.0, shortage=0.0,
                stockout=stockout[i],
                ss=0.0 if policy == "P3" else CSL_Z * float(np.std(err[c], ddof=1))))
        for j, m in enumerate(rms):
            rows.append(dict(policy=policy, item_type="RM", material_code=m, week_id=weeks[p0 + t],
                on_hand=mat_on[m], in_transit=sum(in_tr[m].values()), gross_req=need[j],
                plan_release=0.0, release_qty=order[j], receipt=0.0, shortage=short_mat[j],
                stockout=0.0, ss=ss_m[m]))
    return pd.DataFrame(rows)

led = pd.concat([simulate(p) for p in POLICIES], ignore_index=True)
led.to_sql("fact_sim_ledger", eng, index=False, if_exists="replace", chunksize=50_000)
say(f"[3] fact_sim_ledger: {len(led):,} 行 = {len(POLICIES)} 策略 × ({len(fgs)}+{len(rms)}) × {n_w}")

# ---------- 4. KPI（稳态口径：剔除前 WARMUP 周）----------
def kpi_of(df):
    st = df[df.week_id > weeks[p0 + WARMUP - 1]]
    fg, rm = st[st.item_type == "FG"], st[st.item_type == "RM"]
    fg_all = df[df.item_type == "FG"]
    hold = sum(r.on_hand * cost[r.material_code] * HOLD_RATE / 52 for r in st.itertuples())
    so_cost = sum(r.stockout * margin[r.material_code] for r in df[df.item_type == "FG"].itertuples())  # 缺货成本按全程计
    bw = lambda g, c: (g[g.material_code == c].release_qty.var() / g[g.material_code == c].gross_req.var()
                       if g[g.material_code == c].gross_req.var() > 0 else np.nan)
    bw_fg = float(np.nanmedian([bw(fg, c) for c in fgs]))
    bw_rm = float(np.nanmedian([bw(rm, m) for m in rms]))
    return dict(
        fill_rate=1 - fg.stockout.sum() / fg.gross_req.sum(),
        csl=1 - (fg.stockout > 0).sum() / len(fg),
        stockout_qty=fg.stockout.sum(),
        fg_avg_onhand=fg.on_hand.mean(), rm_avg_onhand=rm.on_hand.mean(),
        rm_shortage_qty=rm.shortage.sum(),
        kit_rate=fg_all.release_qty.sum() / fg_all.plan_release.sum(),
        holding_cost=hold, stockout_cost=so_cost, total_cost=hold + so_cost,
        n_fg_orders=int((fg_all.release_qty > 0).sum()),
        n_po=int((df[df.item_type == "RM"].release_qty > 0).sum()),
        bullwhip_fg=bw_fg, bullwhip_rm=bw_rm)

base = pd.read_sql(text("SELECT * FROM fact_mrp_plan WHERE plan_type='PERFECT'"), eng)
base["_rn"] = base.groupby("material_code").cumcount()
base_st = base[base._rn >= base.lead_weeks]            # 稳态：剔除各物料前 lead_weeks 周
rows = []
for p in POLICIES:
    k = kpi_of(led[led.policy == p]); k.update(policy=p); rows.append(k)
k = dict(policy="PERFECT", fill_rate=1.0, csl=1.0, stockout_qty=0.0,
         fg_avg_onhand=base_st[base_st.item_type == "FG"].on_hand_end.mean(),
         rm_avg_onhand=base_st[base_st.item_type == "RM"].on_hand_end.mean(),
         rm_shortage_qty=0.0, kit_rate=1.0,
         holding_cost=sum(r.on_hand_end * cost[r.material_code] * HOLD_RATE / 52
                          for r in base_st.itertuples()),
         stockout_cost=0.0, total_cost=sum(r.on_hand_end * cost[r.material_code] * HOLD_RATE / 52
                          for r in base_st.itertuples()),
         n_fg_orders=int((base[base.item_type == "FG"].planned_release > 0).sum()),
         n_po=int((base[base.item_type == "RM"].planned_release > 0).sum()),
         bullwhip_fg=np.nan, bullwhip_rm=np.nan); rows.append(k)
kpi = pd.DataFrame(rows)[["policy", "fill_rate", "csl", "stockout_qty", "fg_avg_onhand",
    "rm_avg_onhand", "rm_shortage_qty", "kit_rate", "holding_cost", "stockout_cost", "total_cost",
    "n_fg_orders", "n_po", "bullwhip_fg", "bullwhip_rm"]]
kpi.to_sql("fact_sim_kpi", eng, index=False, if_exists="replace")
say("[4] KPI（库存/持有成本为稳态口径剔除前 5 周；缺货成本按全程计）")
say(f"    {'策略':<9}{'FillRate':>9}{'CSL':>7}{'缺货量':>10}{'持有成本':>12}{'缺货成本':>13}{'总成本':>13}{'齐套率':>7}{'牛鞭FG':>8}")
for r in kpi.itertuples():
    say(f"    {r.policy:<9}{r.fill_rate:>9.4f}{r.csl:>7.3f}{r.stockout_qty:>10,.0f}{r.holding_cost:>12,.0f}"
        f"{r.stockout_cost:>13,.0f}{r.total_cost:>13,.0f}{r.kit_rate:>7.4f}{r.bullwhip_fg:>8.3f}")
mat_cost = float(pd.read_sql(text("""SELECT SUM(d.qty * m.price) v FROM fact_demand_weekly d
    JOIN dim_material m ON m.item_type='FG' AND CAST(SUBSTRING(m.material_code, 4) AS UNSIGNED) = d.item_id
    WHERE d.week_id >= :w"""), eng, params=dict(w=TEST_START)).iloc[0, 0])
P = kpi.set_index("policy")
say(f"[5] 2017 成品销售额（售价口径）{mat_cost:,.0f} 元")
say(f"    不确定性代价（P3 持有成本 − PERFECT）: {P.loc['P3','holding_cost'] - P.loc['PERFECT','holding_cost']:,.0f} 元/年 "
    f"= 销售额的 {(P.loc['P3','holding_cost'] - P.loc['PERFECT','holding_cost'])/mat_cost*100:.4f}%")
say(f"    动态 SS 的效果: CSL {P.loc['P3','csl']:.3f} → {P.loc['P4','csl']:.3f} | "
    f"缺货量 {P.loc['P3','stockout_qty']:,.0f} → {P.loc['P4','stockout_qty']:,.0f} | "
    f"总成本 {P.loc['P3','total_cost']:,.0f} → {P.loc['P4','total_cost']:,.0f} "
    f"（{(1 - P.loc['P4','total_cost']/P.loc['P3','total_cost'])*100:.1f}%）")
(PROC / "sim_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'sim_report.txt'}")
