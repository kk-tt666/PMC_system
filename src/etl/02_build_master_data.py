# 第 2 步：主数据（成品/原材料/客户）+ 单层 BOM
# 产出：dim_material（统一物料主数据）、dim_store（客户区域）、dim_bom（单层 BOM）
# 核心：同一物料被多个成品共用 → 净需求必须汇总后下达
from pathlib import Path
import os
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

# ---------- 1. 机座号目录 ----------
FRAMES = pd.DataFrame([
    dict(frame=71,  n=6,  powers=(0.55, 0.75),       stator=4.2,  wire=1.15, bolts=8,  labor=35, price=480),
    dict(frame=80,  n=10, powers=(0.75, 1.10),       stator=6.5,  wire=1.60, bolts=10, labor=40, price=620),
    dict(frame=90,  n=12, powers=(1.50, 1.80, 2.20), stator=10.5, wire=2.40, bolts=12, labor=50, price=980),
    dict(frame=100, n=10, powers=(2.20, 3.00, 4.00), stator=15.0, wire=3.20, bolts=14, labor=65, price=1450),
    dict(frame=112, n=7,  powers=(4.00, 5.50),       stator=19.5, wire=4.10, bolts=16, labor=75, price=1750),
    dict(frame=132, n=5,  powers=(5.50, 7.50),       stator=27.0, wire=5.20, bolts=18, labor=90, price=2600),
])
COST = dict(FRAME={71:85, 80:105, 90:135, 100:185, 112:225, 132:320},
            EC={71:12, 80:15, 90:19, 100:26, 112:32, 132:45},
            SHAFT={71:18, 80:22, 90:28, 100:38, 112:46, 132:62},
            FAN={71:4.5, 80:5.5, 90:7, 100:9, 112:12, 132:18},
            FC={71:6, 80:7.5, 90:9.5, 100:12, 112:15, 132:21},
            CTN={71:5, 80:6.5, 90:8, 100:11, 112:14, 132:19})
WIRE_BY = {71:"WIRE-1.06", 80:"WIRE-1.06", 90:"WIRE-1.25",
           100:"WIRE-1.25", 112:"WIRE-1.50", 132:"WIRE-1.50"}
BRG_BY = {71:"BRG-6205", 80:"BRG-6205", 90:"BRG-6205",
          100:"BRG-6206", 112:"BRG-6206", 132:"BRG-6208"}

# ---------- 2. 原材料与包材 ----------
def rm(code, name, spec, unit, cost, lt, moq):
    return dict(material_code=code, material_name=name, spec=spec, unit=unit,
                unit_cost=cost, lead_time_days=lt, moq=moq, item_type="RM")

RM = []
for r in FRAMES.itertuples():
    f = r.frame
    RM += [rm(f"FRAME-{f}", f"机座{f}", "铸铁HT200", "件", COST["FRAME"][f], 21, 50),
           rm(f"EC-{f}",    f"端盖{f}", "铸铁HT200", "件", COST["EC"][f],    21, 50),
           rm(f"SHAFT-{f}", f"转轴{f}", "45#钢",    "件", COST["SHAFT"][f], 21, 50),
           rm(f"FAN-{f}",   f"风扇{f}", "工程塑料", "件", COST["FAN"][f],   10, 100),
           rm(f"FC-{f}",    f"风罩{f}", "钢板",     "件", COST["FC"][f],    10, 100),
           rm(f"CARTON-{f}",f"纸箱{f}", "五层瓦楞", "只", COST["CTN"][f],    5, 100)]
RM += [rm("STL-SHEET", "硅钢片",       "50W470冷轧", "kg",  6.50, 14, 500),
       rm("WIRE-1.06", "漆包线φ1.06",  "QZ-2/180",   "kg", 78.00, 14, 50),
       rm("WIRE-1.25", "漆包线φ1.25",  "QZ-2/180",   "kg", 80.00, 14, 50),
       rm("WIRE-1.50", "漆包线φ1.50",  "QZ-2/180",   "kg", 83.00, 14, 50),
       rm("BRG-6205", "深沟球轴承6205","2RS",        "套",  9.50, 28, 200),
       rm("BRG-6206", "深沟球轴承6206","2RS",        "套", 14.00, 28, 200),
       rm("BRG-6208", "深沟球轴承6208","2RS",        "套", 22.00, 35, 100),
       rm("JBOX",     "接线盒",         "铸铝",       "套",  8.00,  7, 100),
       rm("BOLT-M6",  "螺栓M6×20",      "8.8级",      "件",  0.35,  7, 500),
       rm("PLATE",    "铭牌",           "铝",         "片",  0.80,  5, 200)]

# ---------- 3. 成品目录 ----------
fg_rows, idx = [], 0
for r in FRAMES.itertuples():
    for i in range(r.n):
        idx += 1
        pw = r.powers[i % len(r.powers)]
        poles = [2, 4, 6][(i // len(r.powers)) % 3]
        fg_rows.append(dict(material_code=f"FG-{idx:03d}",
                            material_name=f"YE3-{r.frame}M{i+1:02d}-{poles}P {pw:g}kW 三相异步电机",
                            spec=f"机座{r.frame}/{poles}极/{pw:g}kW", unit="台",
                            lead_time_days=7, moq=1, item_type="FG",
                            frame=r.frame, poles=poles, power_kw=pw,
                            price=r.price, labor=r.labor, unit_cost=None))

# ---------- 4. BOM（每成品 12 行）----------
bom = []
for fg in fg_rows:
    f, F = fg["frame"], FRAMES[FRAMES.frame == fg["frame"]].iloc[0]
    for child, qty, scrap, note in [
        ("STL-SHEET", F.stator, 0.08, "定子铁芯"),
        (WIRE_BY[f], F.wire,   0.05, "定子绕组"),
        (f"FRAME-{f}", 1,      0.03, "机座"),
        (f"EC-{f}",    2,      0.03, "端盖"),
        (f"SHAFT-{f}", 1,      0.03, "转轴"),
        (BRG_BY[f],    2,      0.02, "轴承"),
        (f"FAN-{f}",   1,      0.02, "风扇"),
        (f"FC-{f}",    1,      0.02, "风罩"),
        ("JBOX",       1,      0.02, "接线盒"),
        ("BOLT-M6",    int(F.bolts), 0.01, "标准件"),
        ("PLATE",      1,      0.02, "铭牌"),
        (f"CARTON-{f}", 1,     0.02, "包装")]:
        bom.append(dict(parent_code=fg["material_code"], child_code=child,
                        qty_per=qty, scrap_rate=scrap, note=note))
db = pd.DataFrame(bom)

# ---------- 5. 成品标准成本 = Σ(用量×单价) + 人工 ----------
COST_ALL = {m["material_code"]: m["unit_cost"] for m in RM}
for fg in fg_rows:
    rows = db[db.parent_code == fg["material_code"]]
    fg["unit_cost"] = round(float((rows.qty_per * rows.child_code.map(COST_ALL)).sum()
                                  + fg["labor"]), 2)
fg = pd.DataFrame(fg_rows)
fg["cost_ratio"] = (fg.unit_cost / fg.price).round(3)

# ---------- 6. 客户/区域 ----------
stores = pd.DataFrame([
    (1, "华东-上海", "直营", "华东", 0.98, 12), (2, "华东-杭州", "经销", "华东", 0.95, 26),
    (3, "华南-广州", "直营", "华南", 0.98, 15), (4, "华南-深圳", "直营", "华南", 0.98, 18),
    (5, "华北-北京", "直营", "华北", 0.97, 20), (6, "华北-天津", "经销", "华北", 0.95, 8),
    (7, "华中-武汉", "经销", "华中", 0.95, 32), (8, "西南-成都", "经销", "西南", 0.95, 45),
    (9, "西北-西安", "经销", "西北", 0.92, 60), (10, "东北-沈阳","经销", "东北", 0.92, 55),
], columns=["store_id", "store_name", "channel", "region", "service_level", "freight_per_unit"])

# ---------- 7. 入库 ----------
COLS = ["material_code", "material_name", "spec", "unit", "unit_cost",
        "lead_time_days", "moq", "item_type", "frame", "poles", "power_kw", "price"]
dm_rm = pd.DataFrame(RM).assign(frame=None, poles=None, power_kw=None, price=None)
dm = pd.concat([fg.drop(columns=["labor", "cost_ratio"]), dm_rm],
               ignore_index=True)[COLS]
dm.to_sql("dim_material", eng, index=False, if_exists="replace", chunksize=10_000)
stores.to_sql("dim_store", eng, index=False, if_exists="replace")
db.to_sql("dim_bom", eng, index=False, if_exists="replace", chunksize=10_000)
with eng.begin() as c:
    c.execute(text("CREATE OR REPLACE VIEW dim_item AS SELECT material_code AS item_code, "
                   "material_name, spec, unit, unit_cost, price, frame, poles, power_kw "
                   "FROM dim_material WHERE item_type='FG'"))

# ---------- 8. 校验 ----------
say("[1] 规模")
say(f"    dim_material: {len(dm)} 行 | FG {(dm.item_type=='FG').sum()} | RM {(dm.item_type=='RM').sum()}")
say(f"    dim_bom: {len(db)} 行 | 每成品行数唯一值 {db.groupby('parent_code').size().nunique()}")
say(f"    引用完整性: 父项 {db.parent_code.isin(dm.material_code).all()} | "
    f"子项 {db.child_code.isin(dm.material_code).all()}")

shared = db.groupby("child_code").parent_code.nunique().sort_values(ascending=False)
say("[2] 共用件")
say(f"    物料种数 {db.child_code.nunique()} | 被≥2型号共用 {(shared>=2).sum()} 种 | "
    f"被全部50个共用 {int((shared==50).sum())} 种 | 最少共用 {int(shared.min())} 个")
say(f"    Top5: " + ", ".join(f"{k}({v})" for k, v in shared.head(5).items()))

D = pd.Series(10.0, index=fg.material_code)
agg = db.assign(q=db.parent_code.map(D) * db.qty_per).groupby("child_code").q.sum()
say("[3] 一级平衡（每成品需求 10 台）")
say(f"    FRAME-71: {agg['FRAME-71']:.0f} 台 == 10×{len(fg[fg.frame==71])} "
    f"→ {abs(agg['FRAME-71']-10*len(fg[fg.frame==71]))<1e-9}")
say(f"    STL-SHEET: {agg['STL-SHEET']:.1f} kg == 10×Σ用量 "
    f"{10*db[db.child_code=='STL-SHEET'].qty_per.sum():.1f} → "
    f"{abs(agg['STL-SHEET']-10*db[db.child_code=='STL-SHEET'].qty_per.sum())<1e-6}")
say(f"    结论: {'无唯一件，全部物料需汇总净需求' if shared.min()>1 else '存在唯一件'}")

say("[4] 成本率（物料+人工 / 售价）")
say(fg.groupby("frame").agg(n=("material_code", "size"), cost=("unit_cost", "first"),
                           price=("price", "first"))
   .assign(ratio=lambda x: (x.cost/x.price).round(3)).to_string())

say("[5] 客户与需求表对齐")
fact_stores = set(pd.read_sql(text("SELECT DISTINCT store_id FROM fact_demand_weekly"), eng).store_id)
say(f"    dim_store {stores.store_id.tolist()} ⊇ fact {sorted(fact_stores)} "
    f"→ {stores.store_id.isin(fact_stores).all()}")

(PROC / "master_data_report.txt").write_text("\n".join(LOG), encoding="utf-8")
print(f"\n报告: {PROC / 'master_data_report.txt'}")
    