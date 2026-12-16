"""Nguồn giả cho B: giá ngẫu nhiên, đúng định dạng, không cần Internet."""
import random
import time

from common import SYMBOLS, make_message, new_producer, send

prices = dict(zip(SYMBOLS, [100000.0, 3500.0, 600.0, 180.0, 2.0]))
producer = new_producer()
try:
    while True:
        for s in SYMBOLS:
            prices[s] *= 1 + random.uniform(-0.001, 0.001)
            send(producer, make_message(s, prices[s], random.uniform(0.01, 2), time.time() * 1000))
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    producer.flush(5)
