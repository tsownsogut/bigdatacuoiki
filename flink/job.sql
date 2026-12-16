SET 'table.exec.source.idle-timeout' = '5 s';

-- 1. Bảng đầu vào đọc từ topic crypto_raw
CREATE TABLE crypto_raw (
  symbol STRING,
  price DOUBLE,
  volume DOUBLE,
  event_time TIMESTAMP(3),
  WATERMARK FOR event_time AS event_time - INTERVAL '5' SECOND
) WITH (
  'connector' = 'kafka',
  'topic' = 'crypto_raw',
  'properties.bootstrap.servers' = 'redpanda:9092',
  'properties.group.id' = 'flink-crypto-v2',
  'scan.startup.mode' = 'latest-offset',
  'format' = 'json',
  'json.timestamp-format.standard' = 'SQL'
);

-- 2. Bảng đầu ra crypto_agg (đa khung thời gian + OHLC + VWAP + cảnh báo)
CREATE TABLE crypto_agg (
  symbol STRING,
  timeframe STRING,
  window_start TIMESTAMP(3),
  window_end TIMESTAMP(3),
  open_price DOUBLE,
  high_price DOUBLE,
  low_price DOUBLE,
  close_price DOUBLE,
  avg_price DOUBLE,
  vwap DOUBLE,
  total_volume DOUBLE,
  trade_count BIGINT,
  volatility_pct DOUBLE,
  is_alert BOOLEAN
) WITH (
  'connector' = 'kafka',
  'topic' = 'crypto_agg',
  'properties.bootstrap.servers' = 'redpanda:9092',
  'format' = 'json',
  'json.timestamp-format.standard' = 'SQL'
);

-- 3. Chạy song song 2 cửa sổ (5 giây & 1 phút) trong cùng 1 Job
EXECUTE STATEMENT SET
BEGIN

-- Luồng 1: Cửa sổ 5 giây (cập nhật siêu nhanh gần thời gian thực)
INSERT INTO crypto_agg
SELECT
  symbol,
  '5s' AS timeframe,
  window_start,
  window_end,
  FIRST_VALUE(price) AS open_price,
  MAX(price) AS high_price,
  MIN(price) AS low_price,
  LAST_VALUE(price) AS close_price,
  AVG(price) AS avg_price,
  CASE
    WHEN SUM(volume) > 0 THEN SUM(price * volume) / SUM(volume)
    ELSE AVG(price)
  END AS vwap,
  SUM(volume) AS total_volume,
  COUNT(*) AS trade_count,
  CASE
    WHEN MIN(price) > 0 THEN ((MAX(price) - MIN(price)) / MIN(price)) * 100.0
    ELSE 0.0
  END AS volatility_pct,
  CASE
    WHEN MIN(price) > 0 AND ((MAX(price) - MIN(price)) / MIN(price)) * 100.0 >= 0.15 THEN TRUE
    ELSE FALSE
  END AS is_alert
FROM TABLE(
  TUMBLE(TABLE crypto_raw, DESCRIPTOR(event_time), INTERVAL '5' SECOND)
)
GROUP BY symbol, window_start, window_end;

-- Luồng 2: Cửa sổ 1 phút (vẽ nến OHLC tiêu chuẩn)
INSERT INTO crypto_agg
SELECT
  symbol,
  '1m' AS timeframe,
  window_start,
  window_end,
  FIRST_VALUE(price) AS open_price,
  MAX(price) AS high_price,
  MIN(price) AS low_price,
  LAST_VALUE(price) AS close_price,
  AVG(price) AS avg_price,
  CASE
    WHEN SUM(volume) > 0 THEN SUM(price * volume) / SUM(volume)
    ELSE AVG(price)
  END AS vwap,
  SUM(volume) AS total_volume,
  COUNT(*) AS trade_count,
  CASE
    WHEN MIN(price) > 0 THEN ((MAX(price) - MIN(price)) / MIN(price)) * 100.0
    ELSE 0.0
  END AS volatility_pct,
  CASE
    WHEN MIN(price) > 0 AND ((MAX(price) - MIN(price)) / MIN(price)) * 100.0 >= 0.30 THEN TRUE
    ELSE FALSE
  END AS is_alert
FROM TABLE(
  TUMBLE(TABLE crypto_raw, DESCRIPTOR(event_time), INTERVAL '1' MINUTE)
)
GROUP BY symbol, window_start, window_end;

END;