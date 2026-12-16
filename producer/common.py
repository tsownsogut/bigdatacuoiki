"""Phần dùng chung: định dạng tin nhắn đã thống nhất giữa A và B."""
import json
from datetime import datetime, timezone

from confluent_kafka import Producer

BROKER = "localhost:19092"
TOPIC = "crypto_raw"
# Tên trong tin nhắn -> mã trên Binance (giá tính theo USDT)
SYMBOLS = {
    "BTC-USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
    "BNB-USD": "BNBUSDT",
    "SOL-USD": "SOLUSDT",
    "XRP-USD": "XRPUSDT",
}


def make_message(symbol, price, volume, ts_ms):
    t = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    return {
        "symbol": symbol,
        "price": float(price),
        "volume": float(volume),
        "event_time": t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
    }


def new_producer():
    return Producer({"bootstrap.servers": BROKER})


def send(producer, msg):
    producer.produce(TOPIC, key=msg["symbol"], value=json.dumps(msg))
    producer.poll(0)
    print(msg)
