# 面向 PMC 的物料需求预测与库存优化决策支持系统

仿真电机制造企业（SmartMotion，虚构）场景下的 PMC 决策支持系统：用公开真实销量驱动仿真企业的客户订单，Python 生成自洽的 ERP 数据，在此之上做需求预测、MRP 净需求与库存补货优化，并用周滚动仿真比较多种补货策略。

**与 NBA 球员得分预测项目的区别**：本项目不做体育数据采集、得分回归、比赛展示、LLM 问数与赛后复盘；任务是需求预测 + 补货决策，评价体系是缺货率 / 服务水平 / 周转率 / 总成本，系统形态是计划员补货工作台 + 情景仿真 + Excel 报表。

## 项目亮点

| 层面 | 内容 | 关键数字 |
|---|---|---|
| 数据 | 公开真实日销量 → ISO 周聚合入库；SQL 与 pandas 双口径对账 | 913,000 行 → 130,500 行，261 周 × 500 序列，对账 0 差异 |
| 预测 | 8 种方法滚动原点对比（基线 / 池化季节趋势 / LightGBM），严格不使用未来信息 | LightGBM WAPE **2.71%**，naive 6.48%；bias 0.000 |
| MRP | 单层 BOM 展开、提前期倒推下单、MOQ 取整；四项一致性校验 | 96 物料 × 52 周；非负库存 / 提前期偏移 / MOQ 整数倍 / 库存守恒全部通过 |
| 仿真 | 52 周滚动闭环：预测 → 成品计划 → 物料净需求 → 齐套领料 → 发货；P3 零安全库存 / P4 动态安全库存 / P5 动态安全库存 + 交期波动项；三种情景配对实验（基准 / 提前期波动 / 需求突增 20%） | 基准：CSL 70.1% → **94.3%**，总成本 **−71%**（4,015 万 → 1,160 万元/年）；交期波动下 P4 失效（CSL 32.6%），P5 把 CSL 拉回 **60.1%**、总成本再 **−40%** |
| 工程 | 唯一约束 + 幂等写入（删旧再追加）；pytest；Flask 工作台（情景切换）；Excel 报表；Docker Compose 部署 | 13 个测试；MySQL 8 + 数据管道 + Web 一键启动 |

说明：需求为 Kaggle 公开真实销量；企业主数据、BOM、成本与提前期为可复现的仿真设定（seed=42）。

## 目录

```
docs/         方案摘要、系统总方案、决策日志、PMC 业务笔记
config/       config.yaml（seed、路径、数据库）
data/
  raw/        原始数据（不入库，见下方下载说明）
  processed/  周需求表、仿真参数表
sql/          建表、周聚合、可用天数、补货建议、KPI、情景对比 SQL
src/
  etl/          读取真实需求、企业主数据与订单生成器、建库
  forecasting/  基线、LightGBM、分位数预测
  inventory/    安全库存、ROP、策略 P1–P4
  mrp/          BOM 展开、净需求、齐套率
  simulation/   周滚动仿真器、情景运行
  web/          Flask 路由、模板、API
  reports/      Excel 导出
experiments/   实验脚本与结果
tests/         单元测试
```

## 环境准备

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

数据库默认用 SQLite（`data/pmc.db`，自动创建）。要用 MySQL，设置环境变量 `PMC_DB_URL=mysql+pymysql://user:password@localhost:3306/pmc?charset=utf8mb4`。

## 运行顺序

```
python src/etl/01_build_db.py                 # 日/周需求入库
python src/etl/02_build_master_data.py        # 成品、物料、BOM、客户
python src/forecasting/03_baseline_forecast.py   # 4 个基线方法
python src/forecasting/04_forecast_refine.py     # +3 方法，建立唯一键
python src/forecasting/04b_lightgbm_forecast.py  # +LightGBM 滚动预测
python src/mrp/05_mrp_engine.py               # MRP 完美信息基准
python src/simulation/06_rolling_sim.py       # 周滚动仿真：3 情景 × 3 策略（P3 / P4 / P5）
pytest -q                                     # 13 个测试
```

## 系统启动

```
python src/web/app.py        # http://127.0.0.1:5000
```

或 Docker 一键部署（MySQL 8 + 数据管道 + 工作台，首次约 5–10 分钟）：

```
docker compose up -d --build
docker compose logs -f pipeline     # 管道跑完 7 个脚本 + 测试后自动退出，网页随即启动
```

页面：看板（情景切换、策略 KPI、三情景 CSL 对比、预测排名）· 需求预测（选区域/成品，对比各方法）· MRP 净需求（96 物料 52 周计划表）· 库存仿真（选情景与 P3/P4/P5，看库存与短缺）· 导出 Excel 报表（5 个 Sheet）。

## 核心 SQL（`sql/`，DataGrip 中选 `pmc` 库执行）

`001` 预测表去重 + 唯一键（迁移脚本，已执行）· `010` 日→ISO 周聚合 · `011` 可用天数与缺货风险 · `012` 补货建议（MRP 自连接）· `013` 分情景策略 KPI 汇总 · `014` P3/P4/P5 配对对比（窗口函数）

## 数据下载

- Store Item Demand（主）：Kaggle `store-item-demand-forecasting-challenge`，把 `train.csv` 放到 `data/raw/demand-forecasting-kernels-only/`
- UCI Online Retail II（辅）：https://archive.ics.uci.edu/dataset/502/online+retail+ii ，解压到 `data/raw/online_retail_ii/`

## 文档

- `docs/方案摘要.md`：一页纸方案
- `docs/系统总方案.md`：详细设计、公式、数据表、里程碑
- `docs/决策日志.md`：每个设计决定的理由
- `docs/PMC业务笔记.md`：业务理解笔记
