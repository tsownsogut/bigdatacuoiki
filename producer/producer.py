"""Nguồn thật: lấy giao dịch mới từ Binance rồi đẩy vào Redpanda."""
import time

import requests

from common import SYMBOLS, make_message, new_producer, send

URL = "https://data-api.binance.vision/api/v3/aggTrades"
INTERVAL = 2  # giây


def fetch_new(session, pair, last_id):
    """Trả về các giao dịch sau last_id. Lần đầu chỉ lấy giao dịch mới nhất."""
    params = {"symbol": pair, "limit": 1}
    if last_id is not None:
        params = {"symbol": pair, "fromId": last_id + 1, "limit": 1000}
    r = session.get(URL, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def summarize(symbol, trades):
    """Gộp một lần lấy: giá cuối cùng, tổng khối lượng của riêng lần này."""
    last = trades[-1]
    volume = sum(float(t["q"]) for t in trades)
    return make_message(symbol, last["p"], volume, last["T"])


def main():
    producer, session, last_ids = new_producer(), requests.Session(), {}
    try:
        while True:
            for symbol, pair in SYMBOLS.items():
                try:
                    trades = fetch_new(session, pair, last_ids.get(symbol))
                    if trades:
                        last_ids[symbol] = trades[-1]["a"]
                        send(producer, summarize(symbol, trades))
                except requests.RequestException as e:
                    print(f"Lỗi {symbol}: {e}")
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush(5)


if __name__ == "__main__":
    main()
