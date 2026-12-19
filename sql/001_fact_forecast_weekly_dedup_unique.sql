-- 001 修复 fact_forecast_weekly 重复行并加唯一键（MySQL 8）
-- 背景：04 用 append 重复写入 trend，产生 26,000 组重复键
USE pmc;

-- 1. 列类型：TEXT 不能做唯一键（错误 1170），先改 VARCHAR
ALTER TABLE fact_forecast_weekly
  MODIFY week_id VARCHAR(8)  NOT NULL,
  MODIFY method VARCHAR(16) NOT NULL;

-- 2. 去重：已核验两组 trend 行完全一致，DISTINCT 不丢信息
CREATE TEMPORARY TABLE tmp_forecast_dedup AS
  SELECT DISTINCT week_id, store_id, item_id, method, yhat, y_true
  FROM fact_forecast_weekly WHERE method = 'trend';
DELETE FROM fact_forecast_weekly WHERE method = 'trend';
INSERT INTO fact_forecast_weekly (week_id, store_id, item_id, method, yhat, y_true)
  SELECT week_id, store_id, item_id, method, yhat, y_true FROM tmp_forecast_dedup;
DROP TEMPORARY TABLE tmp_forecast_dedup;

-- 3. 唯一键：以后重复写入直接报错，不再静默入库
ALTER TABLE fact_forecast_weekly
  ADD UNIQUE KEY u_forecast (week_id, store_id, item_id, method);
