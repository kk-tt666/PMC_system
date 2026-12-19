# Web 层：PMC 计划员工作台（Flask + Jinja2 + ECharts）
# 页面：看板 / 需求预测 / MRP 净需求 / 库存仿真 / 导出 Excel
# 启动：python src/web/app.py  →  http://127.0.0.1:5000
from pathlib import Path
import os
import sys
import yaml
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, send_file
from sqlalchemy import bindparam, create_engine, text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.reports.excel_export import build_report

cfg = yaml.safe_load(open(ROOT / "config/config.yaml", encoding="utf-8"))
PROC = ROOT / cfg["paths"]["processed_dir"]
eng = create_engine(os.getenv(cfg["database"]["url_env"], cfg["database"]["fallback_url"]))
app = Flask(__name__)
q = lambda sql, **p: pd.read_sql(text(sql), eng, params=p)

def r0(x, n=0):
    """安全四舍五入到 int，供 JSON 序列化"""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else int(round(float(x)))

SCENARIOS = ["BASE", "LEAD_VAR", "DEMAND_SURGE"]
SCEN_NAME = {"BASE": "基准", "LEAD_VAR": "提前期波动", "DEMAND_SURGE": "需求突增 20%"}
ORDER = "FIELD(policy,'P3','P4','P5')"

@app.route("/")
def index():
    scen = request.args.get("scenario", "BASE")
    kpi = q(f"SELECT * FROM fact_sim_kpi WHERE scenario=:s AND policy<>'PERFECT' ORDER BY {ORDER}", s=scen)
    rank = q("""SELECT method, SUM(ABS(yhat-y_true))/SUM(y_true) wape FROM fact_forecast_weekly
                GROUP BY method ORDER BY wape""")
    names = [f"{r.scenario}·{r.policy}" for r in kpi.itertuples()]
    opt_cost = dict(
        tooltip=dict(trigger="axis"), legend=dict(top=0), grid=dict(left=70, right=20, top=40, bottom=30),
        xAxis=dict(type="category", data=names), yAxis=dict(type="value"),
        series=[dict(name="持有成本", type="bar", stack="a", data=[r0(r.holding_cost) for r in kpi.itertuples()]),
                dict(name="缺货成本", type="bar", stack="a", data=[r0(r.stockout_cost) for r in kpi.itertuples()])])
    # 三情景 × 三策略 CSL 对比：验证安全库存是否在"风险来源"不同时仍有效
    allk = q(f"SELECT scenario, policy, csl FROM fact_sim_kpi WHERE policy<>'PERFECT' ORDER BY {ORDER}")
    pols = list(dict.fromkeys(allk.policy))
    opt_scen = dict(
        tooltip=dict(trigger="axis"), legend=dict(top=0), grid=dict(left=50, right=20, top=40, bottom=30),
        xAxis=dict(type="category", data=[SCEN_NAME[s] for s in SCENARIOS]),
        yAxis=dict(type="value", max=100, axisLabel=dict(formatter="{value}%")),
        series=[dict(name=p, type="bar", data=[round(float(allk[(allk.scenario == s) & (allk.policy == p)].csl.iloc[0]) * 100, 1)
                                              for s in SCENARIOS]) for p in pols])
    opt_rank = dict(
        tooltip=dict(trigger="axis", axisPointer=dict(type="shadow")), grid=dict(left=70, right=60, top=10, bottom=30),
        xAxis=dict(type="value"), yAxis=dict(type="category", data=rank.method.tolist()[::-1]),
        series=[dict(type="bar", data=[round(float(v), 4) for v in rank.wape][::-1], itemStyle=dict(color="#1f77b4"),
                     label=dict(show=True, position="right"))])
    k = kpi.set_index("policy")
    p3, p4, p5 = k.loc["P3"], k.loc["P4"], k.loc["P5"]
    best = min(["P4", "P5"], key=lambda p: k.loc[p, "total_cost"])
    cards = [
        ("最佳预测 WAPE", f"{rank.wape.iloc[0]*100:.2f}%", f"{rank.method.iloc[0]}，共 {len(rank)} 个方法对比"),
        (f"{best} 周期服务水平", f"{k.loc[best,'csl']*100:.1f}%", f"P3 零安全库存为 {p3.csl*100:.1f}%（{SCEN_NAME[scen]}）"),
        (f"{best} 总成本降幅", f"{(1-k.loc[best,'total_cost']/p3.total_cost)*100:.0f}%",
         f"{p3.total_cost/1e4:,.0f} 万 → {k.loc[best,'total_cost']/1e4:,.0f} 万元/年"),
        ("物料 / 成品", "46 / 50", "BOM 600 行，MRP 52 周计划 4,992 行"),
    ]
    service = [dict(policy=r.policy, fill_rate=r.fill_rate, csl=r.csl, stockout_qty=r0(r.stockout_qty),
                    holding_cost=r0(r.holding_cost), stockout_cost=r0(r.stockout_cost),
                    total_cost=r0(r.total_cost), kit_rate=r.kit_rate) for r in kpi.itertuples()]
    return render_template("index.html", cards=cards, service=service, opt_cost=opt_cost, opt_rank=opt_rank,
                           opt_scen=opt_scen, scen=scen, scenarios=[(s, SCEN_NAME[s]) for s in SCENARIOS])

@app.route("/forecast")
def forecast():
    stores = q("SELECT store_id, store_name FROM dim_store ORDER BY store_id")
    items = q("""SELECT DISTINCT item_id FROM fact_demand_weekly ORDER BY item_id""")
    store, item = int(request.args.get("store", 1)), int(request.args.get("item", 1))
    methods = request.args.get("methods", "lgbm,pooled,naive").split(",")
    hist = q("""SELECT week_id, qty FROM fact_demand_weekly WHERE store_id=:s AND item_id=:i ORDER BY week_id""", s=store, i=item)
    fc = pd.read_sql(text("""SELECT week_id, method, yhat, y_true FROM fact_forecast_weekly
              WHERE store_id=:s AND item_id=:i AND method IN :ms ORDER BY week_id""")
              .bindparams(bindparam("ms", expanding=True)), eng,
              params=dict(s=store, i=item, ms=methods))
    series = [dict(name="历史需求", type="line", showSymbol=False, lineStyle=dict(width=1, color="#999"),
                   data=[r0(v.qty) for v in hist.itertuples()])]
    test_weeks = sorted(fc.week_id.unique())
    all_weeks = list(hist.week_id)
    true_vals = fc.drop_duplicates("week_id").set_index("week_id").y_true
    series.append(dict(name="实际值", type="line", showSymbol=False, lineStyle=dict(width=2, color="#222"),
                       data=[r0(true_vals.get(w)) for w in all_weeks]))
    colors = dict(lgbm="#d62728", pooled="#1f77b4", pooled_="#1f77b4", ensemble="#9467bd", trend="#ff7f0e",
                  naive="#2ca02c", snaive="#17becf", ma4="#8c564b", snaive_drift="#e377c2")
    for m in methods:
        s = fc[fc.method == m].set_index("week_id").yhat
        if len(s):
            series.append(dict(name=m, type="line", showSymbol=False, lineStyle=dict(width=2, color=colors.get(m)),
                               data=[round(float(s[w]), 1) if w in s.index else None for w in all_weeks]))
    all_weeks = list(hist.week_id)
    true_vals = fc.drop_duplicates("week_id").set_index("week_id").y_true
    opt = dict(
        tooltip=dict(trigger="axis"), legend=dict(top=0, type="scroll"),
        grid=dict(left=60, right=20, top=40, bottom=30),
        xAxis=dict(type="category", data=all_weeks, axisLabel=dict(interval=26)),
        yAxis=dict(type="value"),
        dataZoom=[dict(type="inside")], series=series)
    err = fc.assign(ae=(fc.yhat - fc.y_true).abs()).groupby("method")[["ae", "y_true"]].sum()
    err["wape"] = err.ae / err.y_true
    return render_template("forecast.html", stores=stores, items=items, store=store, item=item,
                           methods=methods, all_methods=["lgbm", "pooled", "ensemble", "trend", "naive", "snaive", "ma4", "snaive_drift"],
                           opt=opt, err=[dict(method=m, wape=f"{r.wape*100:.2f}%") for m, r in err.iterrows()])

@app.route("/mrp")
def mrp():
    mats = q("""SELECT material_code, material_name, item_type, lead_time_days, moq FROM dim_material
                ORDER BY item_type DESC, material_code""")
    code = request.args.get("material", "FG-001")
    plan = q("""SELECT week_id, gross_req, init_onhand, on_hand_end, net_req, planned_receipt,
                       planned_release, release_week, lead_weeks, moq
                FROM fact_mrp_plan WHERE plan_type='PERFECT' AND material_code=:c ORDER BY week_id""", c=code)
    rows = [dict(week=r.week_id, gross=r0(r.gross_req), init=r0(r.init_onhand), poh=r0(r.on_hand_end),
                 net=r0(r.net_req), rec=r0(r.planned_receipt), rel=r0(r.planned_release),
                 rel_week=r.release_week) for r in plan.itertuples()]
    opt = dict(
        tooltip=dict(trigger="axis"), legend=dict(top=0), grid=dict(left=70, right=20, top=40, bottom=30),
        xAxis=dict(type="category", data=plan.week_id.tolist(), axisLabel=dict(interval=3)),
        yAxis=dict(type="value"),
        series=[dict(name="毛需求", type="bar", data=[r0(v) for v in plan.gross_req], itemStyle=dict(color="#c7d7e8")),
                dict(name="计划到货", type="bar", data=[r0(v) for v in plan.planned_receipt], itemStyle=dict(color="#1f77b4")),
                dict(name="期末库存", type="line", data=[r0(v) for v in plan.on_hand_end], lineStyle=dict(color="#d62728", width=2))])
    return render_template("mrp.html", mats=mats, code=code, rows=rows, opt=opt,
                           info=mats[mats.material_code == code].iloc[0].to_dict(),
                           n_orders=int((plan.planned_release > 0).sum()))

@app.route("/inventory")
def inventory():
    policy = request.args.get("policy", "P5")
    scen = request.args.get("scenario", "BASE")
    mats = q("""SELECT material_code, material_name, item_type FROM dim_material ORDER BY item_type DESC, material_code""")
    code = request.args.get("material", "STL-SHEET")
    led = q("""SELECT week_id, on_hand, in_transit, gross_req, release_qty, shortage, stockout
               FROM fact_sim_ledger WHERE scenario=:s AND policy=:p AND material_code=:c ORDER BY week_id""",
             s=scen, p=policy, c=code)
    kpi = q(f"SELECT * FROM fact_sim_kpi WHERE scenario=:s AND policy IN ('P3','P4','P5') ORDER BY {ORDER}", s=scen)
    top = q("""SELECT l.material_code, m.material_name, SUM(l.stockout) so
               FROM fact_sim_ledger l JOIN dim_material m ON m.material_code=l.material_code
               WHERE l.scenario=:s AND l.policy=:p AND l.item_type='FG' GROUP BY 1,2 ORDER BY so DESC LIMIT 10""",
             s=scen, p=policy)
    is_rm = mats.loc[mats.material_code == code, "item_type"].iloc[0] == "RM"
    short_name = "物料短缺" if is_rm else "成品缺货"
    short = led.shortage if is_rm else led.stockout
    opt = dict(
        tooltip=dict(trigger="axis"), legend=dict(top=0), grid=dict(left=70, right=20, top=40, bottom=30),
        xAxis=dict(type="category", data=led.week_id.tolist(), axisLabel=dict(interval=3)),
        yAxis=[dict(type="value", name="库存"), dict(type="value", name="需求", position="right")],
        series=[dict(name="期末库存", type="line", data=[r0(v) for v in led.on_hand], lineStyle=dict(color="#1f77b4", width=2)),
                dict(name="在途 / 在制", type="line", data=[r0(v) for v in led.in_transit], lineStyle=dict(color="#ff7f0e", width=1.5)),
                dict(name="本周需求", type="bar", yAxisIndex=1, data=[r0(v) for v in led.gross_req], itemStyle=dict(color="#c7d7e8")),
                dict(name=short_name, type="bar", data=[r0(v) for v in short], itemStyle=dict(color="#d62728"))])
    return render_template("inventory.html", policy=policy, scen=scen, scenarios=[(s, SCEN_NAME[s]) for s in SCENARIOS],
                           mats=mats, code=code, opt=opt, is_rm=is_rm,
                           kpi=[dict(policy=r.policy, fill=f"{r.fill_rate*100:.2f}%", csl=f"{r.csl*100:.1f}%",
                                     kit=f"{r.kit_rate*100:.2f}%", hold=f"{r.holding_cost/1e4:,.1f}",
                                     so_cost=f"{r.stockout_cost/1e4:,.1f}", total=f"{r.total_cost/1e4:,.1f}")
                                 for r in kpi.itertuples()],
                           top=[dict(code=r.material_code, name=r.material_name, so=r0(r.so)) for r in top.itertuples()])

@app.route("/export")
def export():
    path = build_report(eng, PROC)
    # 精简版 Linux 没有系统 MIME 表，必须显式指定，否则下载时类型变成 octet-stream
    return send_file(path, as_attachment=True, download_name=path.name,
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

if __name__ == "__main__":
    # 容器内需监听 0.0.0.0 才能被宿主机访问；本机默认 127.0.0.1
    app.run(host=os.getenv("PMC_WEB_HOST", "127.0.0.1"), port=int(os.getenv("PMC_WEB_PORT", "5000")), debug=False)
