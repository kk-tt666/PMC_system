import glob
import os
import pandas as pd
import yaml
from src.web.app import app

cfg = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
client = app.test_client()

def _get(url):
    r = client.get(url)
    assert r.status_code == 200, f"{url} -> {r.status_code}"
    return r

def test_pages_render():
    for url in ["/", "/?scenario=LEAD_VAR", "/forecast", "/forecast?store=3&item=7&methods=lgbm,naive",
                "/mrp?material=STL-SHEET", "/inventory?policy=P3&material=FG-005",
                "/inventory?policy=P5&scenario=LEAD_VAR&material=FG-005"]:
        body = _get(url).data.decode("utf-8")
        assert "SmartMotion" in body and "echarts" in body

def test_excel_export():
    proc = cfg["paths"]["processed_dir"]
    before = set(glob.glob(os.path.join(proc, "PMC报表_*.xlsx")))
    r = _get("/export")
    assert r.mimetype == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    new = set(glob.glob(os.path.join(proc, "PMC报表_*.xlsx"))) - before
    assert len(new) == 1, "导出应生成且只生成一个新文件"
    x = pd.ExcelFile(new.pop())
    assert x.sheet_names == ["策略KPI对比", "预测方法排名", "成品缺货Top10", "物料短缺Top10", "MRP净需求计划"]
    assert len(x.parse("策略KPI对比")) == 10 and len(x.parse("预测方法排名")) == 8   # 3 情景 × 3 策略 + PERFECT
