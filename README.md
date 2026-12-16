# Crypto gần thời gian thực (phần A)
    docker compose up -d --build
    pip install -r producer/requirements.txt
    python producer/producer.py
Dừng: Ctrl+C, rồi `docker compose down`. Người làm Flink/dashboard: đọc HANDOFF_B.md.
