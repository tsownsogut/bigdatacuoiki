# Bàn giao cho người B (Flink + Streamlit)

## 1. Chạy môi trường
Cần Docker Desktop và Python 3.10 trở lên. Tại thư mục `crypto`:

    docker compose up -d --build
    pip install -r producer/requirements.txt
    python producer/fake_producer.py

Kiểm tra dữ liệu: `docker compose exec redpanda rpk topic consume crypto_raw -n 5`

Giao diện Flink: http://localhost:8081

## 2. Địa chỉ Redpanda
- Từ Flink (trong Docker): `redpanda:9092`
- Từ Streamlit/Python (trên máy): `localhost:19092`

## 3. Đầu vào: topic `crypto_raw`

    {"symbol":"BTC-USD","price":100000.0,"volume":0.5,"event_time":"2026-12-14 09:00:00.000"}

- 5 mã: BTC-USD, ETH-USD, BNB-USD, SOL-USD, XRP-USD (nguồn thật là cặp USDT trên Binance).
- `event_time` là giờ UTC (giờ Việt Nam trừ 7).
- `volume` là khối lượng của riêng tin đó, nên cộng dồn được.
- Nguồn thật gửi tối đa 1 tin mỗi mã mỗi lượt (khoảng 2 giây); không có giao dịch mới thì không gửi.

## 4. Việc của B
1. Viết `flink/job.sql`: tổng hợp theo cửa sổ 1 phút.
2. Ghi kết quả vào topic `crypto_agg` (đã tạo sẵn).
3. Viết `dashboard/app.py` đọc `crypto_agg`.

Phần đầu `job.sql` có thể dùng luôn:

    SET 'table.exec.source.idle-timeout' = '5 s';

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
      'properties.group.id' = 'flink-crypto',
      'scan.startup.mode' = 'latest-offset',
      'format' = 'json',
      'json.timestamp-format.standard' = 'SQL'
    );

Chạy job: `docker compose exec jobmanager ./bin/sql-client.sh -f /opt/sql/job.sql`

Kết quả cửa sổ 1 phút chỉ hiện sau khi phút đó kết thúc, nên hãy đợi khoảng 2 phút.

## 5. Quy tắc chung
Muốn đổi định dạng tin nhắn, tên topic hoặc `docker-compose.yml` thì báo A trước.
