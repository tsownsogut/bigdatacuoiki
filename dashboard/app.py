import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from confluent_kafka import Consumer

# 1. Cấu hình trang
st.set_page_config(
    page_title="Crypto Pro Realtime Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = Path(__file__).resolve().parent / "crypto_history.db"
API_PORT = 8502
DEFAULT_CASH = 10_000.0

# 2. CSS giao diện Dark Terminal
st.markdown(
    """
    <style>
    .stApp { background-color: #0b0e14; color: #eaecef; }
    .block-container { padding-top: 3.2rem; padding-bottom: 1.5rem; }
    div[data-stale="true"] { opacity: 1 !important; transition: none !important; }
    .live-badge {
        display: inline-flex; align-items: center; gap: 8px;
        background: rgba(14, 203, 129, 0.12);
        border: 1px solid rgba(14, 203, 129, 0.4);
        color: #0ecb81; padding: 4px 12px; border-radius: 999px;
        font-size: 0.82rem; font-weight: 600;
    }
    .live-dot {
        width: 8px; height: 8px; background-color: #0ecb81;
        border-radius: 50%; display: inline-block;
        box-shadow: 0 0 8px #0ecb81;
    }
    .ticker-card {
        background: #161a25; border: 1px solid #242b3d;
        border-radius: 10px; padding: 12px 14px;
    }
    .ticker-header {
        display: flex; justify-content: space-between;
        align-items: center; margin-bottom: 4px;
    }
    .ticker-symbol { font-size: 0.92rem; font-weight: 700; color: #eaecef; }
    .badge-up {
        font-size: 0.76rem; font-weight: 600; color: #0ecb81;
        background: rgba(14, 203, 129, 0.14); padding: 2px 7px; border-radius: 5px;
    }
    .badge-down {
        font-size: 0.76rem; font-weight: 600; color: #f6465d;
        background: rgba(246, 70, 93, 0.14); padding: 2px 7px; border-radius: 5px;
    }
    .ticker-price {
        font-size: 1.35rem; font-weight: 700; color: #ffffff;
        margin-bottom: 4px; font-variant-numeric: tabular-nums;
    }
    .ticker-meta {
        font-size: 0.75rem; color: #848e9c;
        display: flex; justify-content: space-between;
    }
    .sig-card {
        background: #161a25; border: 1px solid #242b3d;
        border-radius: 7px; padding: 8px 10px;
        margin-bottom: 8px; font-size: 0.8rem;
    }
    .sig-bull { border-left: 3px solid #0ecb81; background: rgba(14, 203, 129, 0.08); }
    .sig-bear { border-left: 3px solid #f6465d; background: rgba(246, 70, 93, 0.08); }
    .sig-warn { border-left: 3px solid #f0b90b; background: rgba(240, 185, 11, 0.08); }
    .tele-strip {
        display: flex; flex-wrap: wrap; gap: 18px;
        background: #131722; border: 1px solid #242b3d;
        border-radius: 8px; padding: 7px 14px; margin-bottom: 10px;
        font-size: 0.79rem; color: #848e9c;
    }
    .tele-strip b { color: #eaecef; }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_price(val: float) -> str:
    return f"${val:,.4f}" if val < 10 else f"${val:,.2f}"


# 3. Tầng SQLite (Lưu lịch sử nến + Đo độ trễ + Danh mục Paper Trading)
def init_db() -> None:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candles (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                window_start TEXT NOT NULL,
                window_end TEXT NOT NULL,
                open_price REAL,
                high_price REAL,
                low_price REAL,
                close_price REAL,
                avg_price REAL,
                vwap REAL,
                total_volume REAL,
                trade_count INTEGER,
                volatility_pct REAL,
                is_alert INTEGER,
                ingested_at REAL,
                PRIMARY KEY (symbol, timeframe, window_end)
            )
            """
        )
        # Bổ sung cột ingested_at nếu đang dùng lại file DB cũ
        try:
            conn.execute("ALTER TABLE candles ADD COLUMN ingested_at REAL")
        except sqlite3.OperationalError:
            pass

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_account (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                cash REAL NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO paper_account (id, cash) VALUES (1, ?)",
            (DEFAULT_CASH,),
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_positions (
                symbol TEXT PRIMARY KEY,
                qty REAL NOT NULL,
                avg_cost REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                price REAL NOT NULL,
                total REAL NOT NULL
            )
            """
        )


def save_records(items: list[dict]) -> None:
    if not items:
        return
    now_ts = time.time()
    rows = [
        (
            it["symbol"],
            it["timeframe"],
            it["window_start"],
            it["window_end"],
            float(it["open_price"]),
            float(it["high_price"]),
            float(it["low_price"]),
            float(it["close_price"]),
            float(it["avg_price"]),
            float(it["vwap"]),
            float(it["total_volume"]),
            int(it["trade_count"]),
            float(it.get("volatility_pct", 0.0)),
            1 if it.get("is_alert") else 0,
            now_ts,
        )
        for it in items
    ]
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO candles (
                symbol, timeframe, window_start, window_end,
                open_price, high_price, low_price, close_price,
                avg_price, vwap, total_volume, trade_count,
                volatility_pct, is_alert, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def load_dataframe(timeframe: str, limit_per_symbol: int = 300) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        df = pd.read_sql_query(
            """
            SELECT * FROM (
                SELECT *,
                       ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY window_end DESC) AS rn
                FROM candles
                WHERE timeframe = ?
            )
            WHERE rn <= ?
            ORDER BY symbol ASC, window_end ASC
            """,
            conn,
            params=(timeframe, limit_per_symbol),
        )
    if df.empty:
        return df
    df["window_end_utc"] = pd.to_datetime(df["window_end"], utc=True, errors="coerce")
    df["window_start"] = pd.to_datetime(df["window_start"]) + pd.Timedelta(hours=7)
    df["window_end"] = pd.to_datetime(df["window_end"]) + pd.Timedelta(hours=7)
    # Tính độ trễ đầu-cuối (giây) từ lúc đóng cửa sổ Flink đến lúc nhận ở Dashboard
    if "ingested_at" in df.columns:
        end_epoch = df["window_end_utc"].astype("int64") / 1e9
        df["latency_sec"] = (df["ingested_at"] - end_epoch).clip(lower=0)
    else:
        df["latency_sec"] = pd.NA
    return df


def get_pipeline_stats(timeframe: str) -> dict:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        total_all = conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
        total_tf = conn.execute(
            "SELECT COUNT(*) FROM candles WHERE timeframe = ?", (timeframe,)
        ).fetchone()[0]
        recent = conn.execute(
            """
            SELECT window_end, ingested_at, trade_count
            FROM candles
            WHERE timeframe = ? AND ingested_at IS NOT NULL
            ORDER BY ingested_at DESC
            LIMIT 25
            """,
            (timeframe,),
        ).fetchall()

    latencies = []
    trades_sum = 0
    for w_end, ing, tc in recent:
        trades_sum += int(tc or 0)
        try:
            dt_utc = datetime.strptime(w_end[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            lat = max(0.0, float(ing) - dt_utc.timestamp())
            if lat < 120:  # Bỏ qua các bản ghi lịch sử đọc bù từ trước
                latencies.append(lat)
        except ValueError:
            continue

    avg_lat = sum(latencies) / len(latencies) if latencies else None
    return {
        "total_all": total_all,
        "total_tf": total_tf,
        "avg_latency": avg_lat,
        "recent_trades": trades_sum,
    }


def clear_candles_db() -> None:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute("DELETE FROM candles")


# --- Hàm hỗ trợ Paper Trading ---
def get_paper_state() -> tuple[float, pd.DataFrame, pd.DataFrame]:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        cash = float(conn.execute("SELECT cash FROM paper_account WHERE id = 1").fetchone()[0])
        pos_df = pd.read_sql_query("SELECT symbol, qty, avg_cost FROM paper_positions WHERE qty > 1e-8", conn)
        trades_df = pd.read_sql_query(
            "SELECT ts, symbol, side, qty, price, total FROM paper_trades ORDER BY id DESC LIMIT 30",
            conn,
        )
    return cash, pos_df, trades_df


def execute_paper_order(symbol: str, side: str, usd_amount: float, price: float) -> tuple[bool, str]:
    if price <= 0 or usd_amount <= 0:
        return False, "Giá hoặc số tiền không hợp lệ."

    vn_ts = datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S %d/%m")
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        cash = float(conn.execute("SELECT cash FROM paper_account WHERE id = 1").fetchone()[0])
        row = conn.execute(
            "SELECT qty, avg_cost FROM paper_positions WHERE symbol = ?", (symbol,)
        ).fetchone()
        cur_qty = float(row[0]) if row else 0.0
        cur_avg = float(row[1]) if row else 0.0

        if side == "BUY":
            if usd_amount > cash + 1e-6:
                return False, f"Số dư tiền mặt không đủ (hiện có ${cash:,.2f})."
            buy_qty = usd_amount / price
            new_qty = cur_qty + buy_qty
            new_avg = ((cur_qty * cur_avg) + usd_amount) / new_qty
            conn.execute("UPDATE paper_account SET cash = ? WHERE id = 1", (cash - usd_amount,))
            conn.execute(
                "INSERT OR REPLACE INTO paper_positions (symbol, qty, avg_cost) VALUES (?, ?, ?)",
                (symbol, new_qty, new_avg),
            )
            conn.execute(
                "INSERT INTO paper_trades (ts, symbol, side, qty, price, total) VALUES (?, ?, ?, ?, ?, ?)",
                (vn_ts, symbol, "MUA", buy_qty, price, usd_amount),
            )
            return True, f"Đã MUA {buy_qty:.5f} {symbol} tại {fmt_price(price)}."
        else:
            if cur_qty <= 1e-8:
                return False, f"Bạn chưa nắm giữ {symbol}."
            sell_qty = min(cur_qty, usd_amount / price)
            proceeds = sell_qty * price
            rem_qty = cur_qty - sell_qty
            conn.execute("UPDATE paper_account SET cash = ? WHERE id = 1", (cash + proceeds,))
            if rem_qty <= 1e-8:
                conn.execute("DELETE FROM paper_positions WHERE symbol = ?", (symbol,))
            else:
                conn.execute(
                    "UPDATE paper_positions SET qty = ? WHERE symbol = ?",
                    (rem_qty, symbol),
                )
            conn.execute(
                "INSERT INTO paper_trades (ts, symbol, side, qty, price, total) VALUES (?, ?, ?, ?, ?, ?)",
                (vn_ts, symbol, "BÁN", sell_qty, price, proceeds),
            )
            return True, f"Đã BÁN {sell_qty:.5f} {symbol} tại {fmt_price(price)} (thu ${proceeds:,.2f})."


def reset_paper_account() -> None:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute("UPDATE paper_account SET cash = ? WHERE id = 1", (DEFAULT_CASH,))
        conn.execute("DELETE FROM paper_positions")
        conn.execute("DELETE FROM paper_trades")


# --- Bộ quét tín hiệu thời gian thực ---
def compute_rsi(series: pd.Series, period: int = 7) -> float | None:
    if len(series) < period + 1:
        return None
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    last_loss = loss.iloc[-1]
    last_gain = gain.iloc[-1]
    if pd.isna(last_gain) or pd.isna(last_loss):
        return None
    if last_loss == 0:
        return 100.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def scan_realtime_signals(df: pd.DataFrame) -> list[dict]:
    signals = []
    if df.empty:
        return signals

    for sym, sub in df.groupby("symbol"):
        sub = sub.sort_values("window_end")
        last = sub.iloc[-1]
        t_str = last["window_end"].strftime("%H:%M:%S")
        price_str = fmt_price(last["close_price"])

        # 1. Cảnh báo biên độ từ Apache Flink
        if int(last["is_alert"]) == 1:
            signals.append(
                {
                    "symbol": sym,
                    "tag": "⚡ Flink Volatility",
                    "detail": f"Biên độ ±{last['volatility_pct']:.2f}% ({price_str})",
                    "time": t_str,
                    "level": "warn",
                }
            )

        # 2. Đột biến khối lượng (Volume Spike >= 2x trung bình 10 nến trước)
        if len(sub) >= 6:
            avg_vol = sub["total_volume"].iloc[:-1].tail(10).mean()
            if avg_vol > 0 and last["total_volume"] >= 2.0 * avg_vol:
                ratio = last["total_volume"] / avg_vol
                signals.append(
                    {
                        "symbol": sym,
                        "tag": f"🔥 Volume Spike ({ratio:.1f}x)",
                        "detail": f"KL: {last['total_volume']:.2f} vs TB {avg_vol:.2f}",
                        "time": t_str,
                        "level": "warn",
                    }
                )

        # 3. Cắt đường VWAP (tín hiệu dòng tiền)
        if len(sub) >= 2:
            prev = sub.iloc[-2]
            if prev["close_price"] <= prev["vwap"] and last["close_price"] > last["vwap"]:
                signals.append(
                    {
                        "symbol": sym,
                        "tag": "🟢 Cắt lên VWAP",
                        "detail": f"Giá {price_str} vượt VWAP ({fmt_price(last['vwap'])})",
                        "time": t_str,
                        "level": "bull",
                    }
                )
            elif prev["close_price"] >= prev["vwap"] and last["close_price"] < last["vwap"]:
                signals.append(
                    {
                        "symbol": sym,
                        "tag": "🔴 Cắt xuống VWAP",
                        "detail": f"Giá {price_str} dưới VWAP ({fmt_price(last['vwap'])})",
                        "time": t_str,
                        "level": "bear",
                    }
                )

        # 4. RSI(7) Quá mua / Quá bán
        rsi = compute_rsi(sub["close_price"], period=7)
        if rsi is not None:
            if rsi >= 72:
                signals.append(
                    {
                        "symbol": sym,
                        "tag": f"🔴 RSI Quá mua ({rsi:.0f})",
                        "detail": f"Áp lực chốt lời tại {price_str}",
                        "time": t_str,
                        "level": "bear",
                    }
                )
            elif rsi <= 28:
                signals.append(
                    {
                        "symbol": sym,
                        "tag": f"🟢 RSI Quá bán ({rsi:.0f})",
                        "detail": f"Vùng hồi phục tại {price_str}",
                        "time": t_str,
                        "level": "bull",
                    }
                )

    return signals


def query_chart_payload(symbol: str, timeframe: str, limit: int = 200) -> dict:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        rows = conn.execute(
            """
            SELECT window_end, open_price, high_price, low_price, close_price, vwap, total_volume
            FROM candles
            WHERE symbol = ? AND timeframe = ?
            ORDER BY window_end DESC
            LIMIT ?
            """,
            (symbol, timeframe, limit),
        ).fetchall()

    rows.reverse()
    candles, volumes, vwaps = [], [], []
    seen_ts = set()

    for w_end, o, h, l, c, vwap, vol in rows:
        try:
            dt_utc = datetime.strptime(w_end[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            ts = int(dt_utc.timestamp()) + 7 * 3600
        except ValueError:
            continue
        if ts in seen_ts:
            continue
        seen_ts.add(ts)
        candles.append({"time": ts, "open": o, "high": h, "low": l, "close": c})
        volumes.append(
            {
                "time": ts,
                "value": vol,
                "color": "rgba(14, 203, 129, 0.50)" if c >= o else "rgba(246, 70, 93, 0.50)",
            }
        )
        vwaps.append({"time": ts, "value": vwap})

    return {"candles": candles, "volumes": volumes, "vwaps": vwaps}


# 4. Luồng nền đọc Redpanda + API cục bộ cho biểu đồ TradingView
@st.cache_resource
def start_background_services() -> int:
    init_db()

    def kafka_worker() -> None:
        consumer = Consumer(
            {
                "bootstrap.servers": "127.0.0.1:19092",
                "group.id": f"streamlit-bg-{uuid.uuid4().hex[:8]}",
                "auto.offset.reset": "latest",
                "enable.auto.commit": False,
            }
        )
        consumer.subscribe(["crypto_agg"])
        while True:
            try:
                msgs = consumer.consume(num_messages=500, timeout=0.5)
                batch = []
                for msg in msgs:
                    if msg is None or msg.error():
                        continue
                    try:
                        item = json.loads(msg.value().decode("utf-8"))
                        if "timeframe" in item and "open_price" in item:
                            batch.append(item)
                    except json.JSONDecodeError:
                        continue
                if batch:
                    save_records(batch)
            except Exception:
                time.sleep(1.0)

    class ChartAPIHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/candles":
                self.send_response(404)
                self.end_headers()
                return
            qs = parse_qs(parsed.query)
            symbol = qs.get("symbol", ["BTC-USD"])[0]
            timeframe = qs.get("timeframe", ["5s"])[0]
            limit = int(qs.get("limit", ["200"])[0])
            payload = query_chart_payload(symbol, timeframe, limit)
            body = json.dumps(payload).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    threading.Thread(target=kafka_worker, daemon=True).start()

    port = API_PORT
    for candidate in range(API_PORT, API_PORT + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), ChartAPIHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            port = candidate
            break
        except OSError:
            continue
    return port


active_api_port = start_background_services()

# 5. Sidebar điều khiển
with st.sidebar:
    st.header("⚙️ Điều khiển Terminal")
    timeframe = st.radio(
        "Khung thời gian (Flink Window)",
        options=["5s", "1m"],
        index=0,
        horizontal=True,
        format_func=lambda x: "5 giây" if x == "5s" else "1 phút",
    )
    st.caption("Gợi ý: chọn **1 phút** để mỗi nến gom đủ 20–30 giao dịch và hiện rõ râu nến.")
    refresh_sec = st.slider("Chu kỳ cập nhật mượt (giây)", min_value=2, max_value=15, value=5)
    candle_limit = st.slider("Số nến tải tối đa", min_value=50, max_value=400, value=150, step=50)
    show_vwap = st.checkbox("Hiện đường VWAP", value=True)

    st.divider()
    if st.button("🗑️ Xóa lịch sử nến SQLite", use_container_width=True):
        clear_candles_db()
        st.rerun()


# 6. KHU VỰC 1: Header + Thanh Telemetry Pipeline + 5 Thẻ giá Live
def render_live_tickers() -> None:
    vn_now = datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S • %d/%m/%Y")
    stats = get_pipeline_stats(timeframe)
    lat_text = f"{stats['avg_latency']:.1f}s" if stats["avg_latency"] is not None else "Đang đo..."

    h1, h2 = st.columns([3, 1.3])
    with h1:
        st.markdown(f"### 📈 Crypto Pro Realtime Terminal • Khung `{timeframe}`")
    with h2:
        st.markdown(
            f"""
            <div style="text-align:right; padding-top:6px;">
                <span class="live-badge"><span class="live-dot"></span>LIVE • {vn_now} (VN)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="tele-strip">
            <span>🛰️ Pipeline: <b>Redpanda → Flink ({timeframe}) → SQLite</b></span>
            <span>⏱️ Độ trễ đầu–cuối (gồm Watermark 5s): <b>{lat_text}</b></span>
            <span>📦 Tổng nến đã xử lý: <b>{stats['total_all']:,}</b> (khung {timeframe}: <b>{stats['total_tf']:,}</b>)</span>
            <span>⚡ Giao dịch gần nhất (25 nến): <b>{stats['recent_trades']:,}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_t = load_dataframe(timeframe=timeframe, limit_per_symbol=2)
    if df_t.empty:
        st.info(f"Đang chờ dữ liệu khung `{timeframe}` từ Flink...")
        return

    symbols = sorted(df_t["symbol"].unique())
    t_cols = st.columns(len(symbols))
    for col, sym in zip(t_cols, symbols):
        sub = df_t[df_t["symbol"] == sym].sort_values("window_end")
        last = sub.iloc[-1]
        prev_close = sub.iloc[-2]["close_price"] if len(sub) >= 2 else last["open_price"]
        pct = ((last["close_price"] - prev_close) / prev_close * 100.0) if prev_close else 0.0
        is_up = pct >= 0
        cls = "badge-up" if is_up else "badge-down"
        sign = "+" if is_up else ""

        with col:
            st.markdown(
                f"""
                <div class="ticker-card">
                    <div class="ticker-header">
                        <span class="ticker-symbol">{sym}</span>
                        <span class="{cls}">{sign}{pct:.2f}%</span>
                    </div>
                    <div class="ticker-price">{fmt_price(last['close_price'])}</div>
                    <div class="ticker-meta">
                        <span>VWAP: {fmt_price(last['vwap'])}</span>
                        <span>Vol: {last['total_volume']:,.2f}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


ticker_fragment = st.fragment(run_every=refresh_sec)(render_live_tickers)
ticker_fragment()

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# 7. KHU VỰC 2: Biểu đồ nến mượt không nháy + Bộ quét tín hiệu thời gian thực
all_symbols = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD"]
selected_symbol = st.radio(
    "Chọn cặp giao dịch:",
    options=all_symbols,
    horizontal=True,
    label_visibility="collapsed",
)

main_col, sig_col = st.columns([3.2, 1.2])

with main_col:
    tv_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        html, body {{
          margin: 0; padding: 0; background: #161a25;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          color: #eaecef; overflow: hidden;
        }}
        .wrap {{
          border: 1px solid #242b3d; border-radius: 10px; overflow: hidden;
          background: #161a25;
        }}
        .ohlc-bar {{
          display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
          padding: 9px 14px; font-size: 13px; color: #848e9c;
          border-bottom: 1px solid #242b3d; background: #131722;
          font-variant-numeric: tabular-nums;
        }}
        .ohlc-bar b {{ color: #eaecef; }}
        .val {{ color: #eaecef; font-weight: 600; }}
        .up {{ color: #0ecb81; }}
        .down {{ color: #f6465d; }}
        .vwap-lbl {{ color: #38bdf8; }}
        #chart {{ width: 100%; height: 465px; position: relative; }}
        #empty-msg {{
          position: absolute; inset: 0; display: flex;
          align-items: center; justify-content: center;
          color: #848e9c; font-size: 14px; z-index: 5; pointer-events: none;
        }}
      </style>
    </head>
    <body>
      <div class="wrap">
        <div class="ohlc-bar">
          <span><b>{selected_symbol}</b> ({timeframe})</span>
          <span>O: <span id="o" class="val">--</span></span>
          <span>H: <span id="h" class="val up">--</span></span>
          <span>L: <span id="l" class="val down">--</span></span>
          <span>C: <span id="c" class="val">--</span></span>
          <span>Vol: <span id="v" class="val">--</span></span>
          <span class="vwap-lbl">● VWAP: <span id="vw">--</span></span>
          <span style="margin-left:auto; font-size:12px;">Tự cập nhật mỗi {refresh_sec}s</span>
        </div>
        <div id="chart">
          <div id="empty-msg">Đang chờ nến {selected_symbol} ({timeframe}) từ Flink...</div>
        </div>
      </div>

      <script>
        const API_URL = "http://127.0.0.1:{active_api_port}/candles?symbol={selected_symbol}&timeframe={timeframe}&limit={candle_limit}";
        const SHOW_VWAP = {"true" if show_vwap else "false"};
        const REFRESH_MS = {refresh_sec * 1000};

        const container = document.getElementById("chart");
        const emptyMsg = document.getElementById("empty-msg");

        const chart = LightweightCharts.createChart(container, {{
          layout: {{ background: {{ type: "solid", color: "#161a25" }}, textColor: "#848e9c" }},
          grid: {{ vertLines: {{ color: "#1f2636" }}, horzLines: {{ color: "#1f2636" }} }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
          rightPriceScale: {{ borderColor: "#242b3d" }},
          timeScale: {{ borderColor: "#242b3d", timeVisible: true, secondsVisible: true }},
        }});

        const candleSeries = chart.addCandlestickSeries({{
          upColor: "#0ecb81", downColor: "#f6465d",
          borderUpColor: "#0ecb81", borderDownColor: "#f6465d",
          wickUpColor: "#0ecb81", wickDownColor: "#f6465d",
        }});
        candleSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.08, bottom: 0.24 }} }});

        const volumeSeries = chart.addHistogramSeries({{
          priceFormat: {{ type: "volume" }}, priceScaleId: "",
        }});
        volumeSeries.priceScale().applyOptions({{ scaleMargins: {{ top: 0.78, bottom: 0 }} }});

        const vwapSeries = SHOW_VWAP ? chart.addLineSeries({{
          color: "#38bdf8", lineWidth: 1.5, lineStyle: 2,
          priceLineVisible: false, lastValueVisible: false,
        }}) : null;

        let initialized = false;
        let lastTime = 0;

        function fmt(n) {{
          if (n === undefined || n === null) return "--";
          return n < 10 ? "$" + n.toFixed(4) : "$" + n.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
        }}

        function updateHeader(c, v, vw) {{
          document.getElementById("o").textContent = fmt(c.open);
          document.getElementById("h").textContent = fmt(c.high);
          document.getElementById("l").textContent = fmt(c.low);
          const cEl = document.getElementById("c");
          cEl.textContent = fmt(c.close);
          cEl.className = "val " + (c.close >= c.open ? "up" : "down");
          document.getElementById("v").textContent = v ? v.value.toFixed(3) : "--";
          document.getElementById("vw").textContent = vw ? fmt(vw.value) : "--";
        }}

        async function fetchAndUpdate() {{
          try {{
            const res = await fetch(API_URL);
            const data = await res.json();
            if (!data.candles || data.candles.length === 0) return;

            emptyMsg.style.display = "none";
            const lastIdx = data.candles.length - 1;
            const latestC = data.candles[lastIdx];

            if (!initialized) {{
              const prec = latestC.close < 10 ? 4 : 2;
              const minMove = latestC.close < 10 ? 0.0001 : 0.01;
              candleSeries.applyOptions({{ priceFormat: {{ type: "price", precision: prec, minMove: minMove }} }});
              candleSeries.setData(data.candles);
              volumeSeries.setData(data.volumes);
              if (vwapSeries) vwapSeries.setData(data.vwaps);
              chart.timeScale().fitContent();
              initialized = true;
              lastTime = latestC.time;
            }} else {{
              for (let i = 0; i < data.candles.length; i++) {{
                if (data.candles[i].time >= lastTime) {{
                  candleSeries.update(data.candles[i]);
                  volumeSeries.update(data.volumes[i]);
                  if (vwapSeries) vwapSeries.update(data.vwaps[i]);
                  lastTime = data.candles[i].time;
                }}
              }}
            }}
            updateHeader(latestC, data.volumes[lastIdx], data.vwaps[lastIdx]);
          }} catch (err) {{
            console.error(err);
          }}
        }}

        new ResizeObserver(() => {{
          chart.applyOptions({{ width: container.clientWidth, height: container.clientHeight }});
        }}).observe(container);

        fetchAndUpdate();
        setInterval(fetchAndUpdate, REFRESH_MS);
      </script>
    </body>
    </html>
    """
    components.html(tv_html, height=515)

with sig_col:
    def render_signal_scanner() -> None:
        st.markdown("#### 📡 Bộ quét tín hiệu")
        df_s = load_dataframe(timeframe=timeframe, limit_per_symbol=30)
        if df_s.empty:
            st.caption("Đang chờ dữ liệu từ Flink...")
            return
        sigs = scan_realtime_signals(df_s)
        if not sigs:
            st.caption("Thị trường đang đi ngang (chưa có tín hiệu RSI, VWAP hay Volume Spike).")
            return
        for s in sigs[:8]:
            cls = f"sig-{s['level']}"
            st.markdown(
                f"""
                <div class="sig-card {cls}">
                    <div style="display:flex; justify-content:space-between;">
                        <b>{s['symbol']}</b>
                        <span style="color:#848e9c;">{s['time']}</span>
                    </div>
                    <div style="font-weight:600; margin-top:2px;">{s['tag']}</div>
                    <div style="color:#b7bdc6; font-size:0.76rem;">{s['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    signal_fragment = st.fragment(run_every=refresh_sec)(render_signal_scanner)
    signal_fragment()

# 8. KHU VỰC 3: 4 Tab chức năng chuyên sâu
st.divider()
tab_trade, tab_leadlag, tab_multi, tab_tele = st.tabs(
    [
        "💼 Giả lập giao dịch (Paper Trading)",
        "⚡ Sức mạnh Altcoin vs BTC",
        "📊 Phân tích đa coin",
        "🛰️ Hiệu năng Big Data & Tổng quan",
    ]
)

# --- TAB 1: PAPER TRADING & LIVE PNL ---
with tab_trade:
    pt_order_col, pt_port_col = st.columns([1.15, 2.25])

    with pt_order_col:
        st.markdown("#### Đặt lệnh theo giá Flink")
        df_latest_pt = load_dataframe(timeframe=timeframe, limit_per_symbol=1)
        latest_prices_pt = (
            dict(zip(df_latest_pt["symbol"], df_latest_pt["close_price"]))
            if not df_latest_pt.empty
            else {}
        )
        avail_syms = sorted(latest_prices_pt.keys()) if latest_prices_pt else all_symbols

        order_sym = st.selectbox("Chọn đồng coin", options=avail_syms, key="pt_sym")
        cur_p = latest_prices_pt.get(order_sym, 0.0)
        st.caption(f"Giá khớp dự kiến: **{fmt_price(cur_p) if cur_p > 0 else 'Chưa có dữ liệu'}**")

        order_usd = st.number_input(
            "Giá trị lệnh (USD)",
            min_value=10.0,
            max_value=100_000.0,
            value=1000.0,
            step=100.0,
            key="pt_usd",
        )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("🟢 MUA ngay", use_container_width=True, disabled=cur_p <= 0):
                ok, msg = execute_paper_order(order_sym, "BUY", order_usd, cur_p)
                st.success(msg) if ok else st.error(msg)
        with b2:
            if st.button("🔴 BÁN ngay", use_container_width=True, disabled=cur_p <= 0):
                ok, msg = execute_paper_order(order_sym, "SELL", order_usd, cur_p)
                st.success(msg) if ok else st.error(msg)

        if st.button("🔄 Đặt lại vốn ảo $10,000", use_container_width=True):
            reset_paper_account()
            st.info("Đã khôi phục tài khoản giả lập về $10,000.")

    with pt_port_col:
        def render_live_portfolio() -> None:
            cash, pos_df, trades_df = get_paper_state()
            df_p = load_dataframe(timeframe=timeframe, limit_per_symbol=1)
            price_map = dict(zip(df_p["symbol"], df_p["close_price"])) if not df_p.empty else {}

            holdings_val = 0.0
            holdings_rows = []
            for _, r in pos_df.iterrows():
                sym = r["symbol"]
                qty = float(r["qty"])
                avg_c = float(r["avg_cost"])
                live_p = float(price_map.get(sym, avg_c))
                mkt_val = qty * live_p
                pnl_usd = (live_p - avg_c) * qty
                pnl_pct = ((live_p - avg_c) / avg_c * 100.0) if avg_c > 0 else 0.0
                holdings_val += mkt_val
                holdings_rows.append(
                    {
                        "Mã": sym,
                        "Số lượng": qty,
                        "Giá vốn TB": avg_c,
                        "Giá hiện tại": live_p,
                        "Giá trị (USD)": mkt_val,
                        "Lãi/Lỗ ($)": pnl_usd,
                        "Lãi/Lỗ (%)": pnl_pct,
                    }
                )

            total_equity = cash + holdings_val
            total_pnl = total_equity - DEFAULT_CASH
            total_pnl_pct = (total_pnl / DEFAULT_CASH) * 100.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng tài sản", f"${total_equity:,.2f}", f"{total_pnl:+,.2f} ({total_pnl_pct:+.2f}%)")
            m2.metric("Tiền mặt (USD)", f"${cash:,.2f}")
            m3.metric("Giá trị Coin đang giữ", f"${holdings_val:,.2f}")
            m4.metric("Số mã nắm giữ", f"{len(holdings_rows)}")

            st.markdown("**Danh mục đang nắm giữ (cập nhật PnL trực tiếp)**")
            if not holdings_rows:
                st.caption("Chưa có vị thế nào. Hãy bấm MUA ở khung bên trái để thử nghiệm.")
            else:
                st.dataframe(
                    pd.DataFrame(holdings_rows),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Số lượng": st.column_config.NumberColumn(format="%.5f"),
                        "Giá vốn TB": st.column_config.NumberColumn(format="$%.4f"),
                        "Giá hiện tại": st.column_config.NumberColumn(format="$%.4f"),
                        "Giá trị (USD)": st.column_config.NumberColumn(format="$%,.2f"),
                        "Lãi/Lỗ ($)": st.column_config.NumberColumn(format="$%+.2f"),
                        "Lãi/Lỗ (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    },
                )

            with st.expander("📜 Lịch sử khớp lệnh giả lập"):
                if trades_df.empty:
                    st.caption("Chưa có giao dịch nào.")
                else:
                    st.dataframe(
                        trades_df.rename(
                            columns={
                                "ts": "Thời gian",
                                "symbol": "Mã",
                                "side": "Lệnh",
                                "qty": "Số lượng",
                                "price": "Giá khớp",
                                "total": "Giá trị (USD)",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

        port_fragment = st.fragment(run_every=refresh_sec)(render_live_portfolio)
        port_fragment()

# --- Chuẩn bị dữ liệu cho các Tab phân tích ---
df_all = load_dataframe(timeframe=timeframe, limit_per_symbol=candle_limit)

# --- TAB 2: SỨC MẠNH ALTCOIN SO VỚI BTC (LEAD-LAG) ---
with tab_leadlag:
    ll_h1, ll_h2 = st.columns([4, 1])
    with ll_h1:
        st.markdown("#### Độ lệch hiệu suất Altcoin so với BTC (`% Altcoin − % BTC`)")
        st.caption("Đường nằm trên `0%` nghĩa là Altcoin đang chạy khỏe hơn BTC; dưới `0%` là đang yếu/trễ nhịp hơn BTC.")
    with ll_h2:
        if st.button("🔄 Làm mới biểu đồ", key="refresh_ll", use_container_width=True):
            st.rerun()

    if df_all.empty or "BTC-USD" not in df_all["symbol"].unique():
        st.info("Cần có dữ liệu của BTC-USD và các Altcoin để tính sức mạnh tương đối.")
    else:
        piv_close = df_all.pivot_table(index="window_end", columns="symbol", values="close_price").ffill().dropna()
        if len(piv_close) < 2 or "BTC-USD" not in piv_close.columns:
            st.info("Đang chờ đủ mốc thời gian đồng bộ giữa BTC và Altcoin...")
        else:
            pct_from_start = (piv_close / piv_close.iloc[0] - 1.0) * 100.0
            alt_cols = [c for c in pct_from_start.columns if c != "BTC-USD"]
            spread_df = pct_from_start[alt_cols].sub(pct_from_start["BTC-USD"], axis=0)

            s_cols = st.columns(len(alt_cols))
            for col, alt in zip(s_cols, alt_cols):
                val = float(spread_df[alt].iloc[-1])
                status = "Khỏe hơn BTC" if val >= 0 else "Yếu hơn BTC"
                col.metric(label=alt, value=f"{val:+.3f}%", delta=status)

            ll_fig = go.Figure()
            palette = ["#0ecb81", "#f0b90b", "#a855f7", "#38bdf8"]
            for idx, alt in enumerate(alt_cols):
                ll_fig.add_trace(
                    go.Scatter(
                        x=spread_df.index,
                        y=spread_df[alt],
                        mode="lines",
                        name=f"{alt} vs BTC",
                        line=dict(width=2, color=palette[idx % len(palette)]),
                    )
                )
            ll_fig.add_hline(y=0, line_dash="dash", line_color="#9ca3af", line_width=1)
            ll_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161a25",
                plot_bgcolor="#161a25",
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
                hovermode="x unified",
                yaxis=dict(ticksuffix="%", side="right", gridcolor="#1f2636"),
                xaxis=dict(gridcolor="#1f2636"),
            )
            st.plotly_chart(ll_fig, use_container_width=True, config={"displaylogo": False})

# --- TAB 3: PHÂN TÍCH ĐA COIN ---
with tab_multi:
    m_h1, m_h2 = st.columns([4, 1])
    with m_h1:
        st.markdown("#### So sánh hiệu suất, tương quan & dòng tiền USD")
    with m_h2:
        if st.button("🔄 Cập nhật phân tích", key="refresh_multi", use_container_width=True):
            st.rerun()

    if df_all.empty:
        st.info("Chưa có dữ liệu tổng hợp.")
    else:
        symbols_present = sorted(df_all["symbol"].unique())
        c1, c2 = st.columns(2)
        with c1:
            comp_fig = go.Figure()
            palette = ["#3b82f6", "#0ecb81", "#f0b90b", "#a855f7", "#f6465d"]
            for idx, sym in enumerate(symbols_present):
                s_df = df_all[df_all["symbol"] == sym].sort_values("window_end").tail(60)
                base = s_df["close_price"].iloc[0]
                if base > 0:
                    comp_fig.add_trace(
                        go.Scatter(
                            x=s_df["window_end"],
                            y=(s_df["close_price"] / base - 1.0) * 100.0,
                            mode="lines",
                            name=sym,
                            line=dict(width=2, color=palette[idx % len(palette)]),
                        )
                    )
            comp_fig.add_hline(y=0, line_dash="dash", line_color="#4b5563", line_width=1)
            comp_fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161a25",
                plot_bgcolor="#161a25",
                height=310,
                margin=dict(l=10, r=10, t=34, b=10),
                title=dict(text="Hiệu suất tương đối (%)", font=dict(size=13)),
                hovermode="x unified",
                yaxis=dict(ticksuffix="%", side="right", gridcolor="#1f2636"),
                xaxis=dict(gridcolor="#1f2636"),
            )
            st.plotly_chart(comp_fig, use_container_width=True, config={"displaylogo": False})

        with c2:
            piv = df_all.pivot_table(index="window_end", columns="symbol", values="close_price").pct_change().dropna()
            if len(piv) < 3:
                st.info("Cần ít nhất 4 nến đồng bộ giữa các đồng coin để tính ma trận tương quan.")
            else:
                corr = piv.corr().round(2)
                hm = go.Figure(
                    data=go.Heatmap(
                        z=corr.values,
                        x=corr.columns,
                        y=corr.index,
                        zmin=-1,
                        zmax=1,
                        colorscale="RdBu",
                        text=corr.values,
                        texttemplate="%{text:.2f}",
                    )
                )
                hm.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161a25",
                    plot_bgcolor="#161a25",
                    height=310,
                    margin=dict(l=10, r=10, t=34, b=10),
                    title=dict(text="Ma trận tương quan biến động", font=dict(size=13)),
                )
                st.plotly_chart(hm, use_container_width=True, config={"displaylogo": False})

# --- TAB 4: HIỆU NĂNG BIG DATA (TELEMETRY) & BẢNG TỔNG QUAN ---
with tab_tele:
    if df_all.empty:
        st.info("Chưa có dữ liệu để đo hiệu năng.")
    else:
        lat_df = df_all.dropna(subset=["latency_sec"])
        lat_df = lat_df[lat_df["latency_sec"] < 120].sort_values("window_end").tail(100)

        t1, t2 = st.columns([1.2, 1.8])
        with t1:
            if lat_df.empty:
                st.info("Đang thu thập mẫu đo độ trễ cho các nến mới...")
            else:
                lat_fig = go.Figure()
                lat_fig.add_trace(
                    go.Scatter(
                        x=lat_df["window_end"],
                        y=lat_df["latency_sec"],
                        mode="lines+markers",
                        marker=dict(size=4, color="#38bdf8"),
                        line=dict(color="#38bdf8", width=1.8),
                        name="Độ trễ (giây)",
                    )
                )
                lat_fig.add_hline(
                    y=5.0,
                    line_dash="dot",
                    line_color="#f0b90b",
                    annotation_text="Watermark Flink (5s)",
                )
                lat_fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#161a25",
                    plot_bgcolor="#161a25",
                    height=310,
                    margin=dict(l=10, r=10, t=34, b=10),
                    title=dict(text="Độ trễ đầu–cuối Pipeline (giây)", font=dict(size=13)),
                    yaxis=dict(ticksuffix="s", side="right", gridcolor="#1f2636"),
                    xaxis=dict(gridcolor="#1f2636"),
                )
                st.plotly_chart(lat_fig, use_container_width=True, config={"displaylogo": False})

        with t2:
            st.markdown("**Bảng tổng quan thị trường (Cửa sổ mới nhất)**")
            overview_rows = []
            for sym in sorted(df_all["symbol"].unique()):
                sub = df_all[df_all["symbol"] == sym].sort_values("window_end")
                last = sub.iloc[-1]
                prev_c = sub.iloc[-2]["close_price"] if len(sub) >= 2 else last["open_price"]
                pct = ((last["close_price"] - prev_c) / prev_c * 100.0) if prev_c else 0.0
                rsi_val = compute_rsi(sub["close_price"], period=7)
                overview_rows.append(
                    {
                        "Mã": sym,
                        "Đóng cửa": last["close_price"],
                        "Biến động (%)": pct,
                        "VWAP": last["vwap"],
                        "RSI(7)": rsi_val,
                        "Khối lượng": last["total_volume"],
                        "Giá trị (USD)": last["vwap"] * last["total_volume"],
                        "Số GD": int(last["trade_count"]),
                        "Cập nhật": last["window_end"].strftime("%H:%M:%S"),
                    }
                )
            st.dataframe(
                pd.DataFrame(overview_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Đóng cửa": st.column_config.NumberColumn(format="$%.4f"),
                    "Biến động (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "VWAP": st.column_config.NumberColumn(format="$%.4f"),
                    "RSI(7)": st.column_config.NumberColumn(format="%.1f"),
                    "Giá trị (USD)": st.column_config.NumberColumn(format="$%,.2f"),
                },
            )