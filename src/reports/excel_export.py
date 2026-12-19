# 报表导出：从数据库生成 PMC 分析报表（Excel，多 Sheet）
# 被 web 层的"导出报表"按钮调用，也可单独 import 使用
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sqlalchemy import text

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")


def build_report(eng, out_dir: Path) -> Path:
    q = lambda s: pd.read_sql(text(s), eng)
    kpi = q("SELECT * FROM fact_sim_kpi ORDER BY FIELD(scenario,'BASE','LEAD_VAR','DEMAND_SURGE'), FIELD(policy,'P3','P4','P5','PERFECT')")
    rank = q("""SELECT method, COUNT(*) n_weeks_series, ROUND(SUM(ABS(yhat-y_true))/SUM(y_true), 4) wape,
                ROUND(SUM(yhat)/SUM(y_true)-1, 4) bias
                FROM fact_forecast_weekly GROUP BY method ORDER BY wape""")
    # 成品层缺货按成品聚合（仿真按成品汇总，不分门店）；取基准情景、零安全库存策略，即"不做优化时的问题清单"
    top_so = q("""SELECT l.material_code, m.material_name, ROUND(SUM(l.stockout)) stockout_qty,
                     ROUND(SUM(l.stockout) * (MAX(m.price) - MAX(m.unit_cost))) stockout_cost
                  FROM fact_sim_ledger l JOIN dim_material m ON m.material_code = l.material_code
                 WHERE l.item_type = 'FG' AND l.scenario = 'BASE' AND l.policy = 'P3' GROUP BY 1, 2 ORDER BY stockout_qty DESC""")
    short_rm = q("""SELECT l.material_code, m.material_name, ROUND(SUM(l.shortage)) shortage_qty,
                       ROUND(AVG(l.gross_req)) avg_weekly_req
                    FROM fact_sim_ledger l JOIN dim_material m ON m.material_code = l.material_code
                   WHERE l.item_type = 'RM' AND l.scenario = 'BASE' AND l.policy = 'P3' GROUP BY 1, 2 ORDER BY shortage_qty DESC""")
    mrp = q("""SELECT plan_type, material_code, item_type, week_id, ROUND(gross_req) gross_req,
                  ROUND(init_onhand) init_onhand, ROUND(on_hand_end) on_hand_end, ROUND(net_req) net_req,
                  ROUND(planned_receipt) planned_receipt, ROUND(planned_release) planned_release,
                  release_week, lead_weeks, moq
               FROM fact_mrp_plan WHERE plan_type = 'PERFECT'
               ORDER BY item_type, material_code, week_id""")

    out = Path(out_dir) / f"PMC报表_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        kpi.to_excel(xw, sheet_name="策略KPI对比", index=False)
        rank.to_excel(xw, sheet_name="预测方法排名", index=False)
        top_so.head(10).to_excel(xw, sheet_name="成品缺货Top10", index=False)
        short_rm.head(10).to_excel(xw, sheet_name="物料短缺Top10", index=False)
        mrp.to_excel(xw, sheet_name="MRP净需求计划", index=False)
        for ws in xw.book.worksheets:
            for c in ws[1]:
                c.fill, c.font, c.alignment = HEADER_FILL, HEADER_FONT, Alignment(horizontal="center")
            for i, col in enumerate(ws.columns, 1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(width + 2, 9), 40)
            ws.freeze_panes = "A2"
    return out
