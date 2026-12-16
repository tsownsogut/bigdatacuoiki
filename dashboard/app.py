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

# 2. CSS nền tối + tắt hiệu ứng mờ khi thẻ giá cập nhật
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
    .alert-item {
        background: rgba(246, 70, 93, 0.10);
        border-left: 3px solid #f6465d;
        padding: 8px 10px; border-radius: 6px;
        margin-bottom: 8px; font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_price(val: float) -> str:
    return f"${val:,.4f}" if val < 10 else f"${val:,.2f}"


# 3. SQLite chế độ WAL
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
                PRIMARY KEY (symbol, timeframe, window_end)
            )
            """
        )


def save_records(items: list[dict]) -> None:
    if not items:
        return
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
        )
        for it in items
    ]
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO candles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
    df["window_start"] = pd.to_datetime(df["window_start"]) + pd.Timedelta(hours=7)
    df["window_end"] = pd.to_datetime(df["window_end"]) + pd.Timedelta(hours=7)
    return df


def clear_db() -> None:
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute("DELETE FROM candles")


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
            # Cộng 7 tiếng để trục thời gian của TradingView hiển thị đúng giờ Việt Nam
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


# 4. Khởi chạy 2 luồng nền duy nhất (1 luồng đọc Redpanda liên tục + 1 API cục bộ cấp JSON cho biểu đồ)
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
            return  # Tắt log thừa trên terminal

    threading.Thread(target=kafka_worker, daemon=True).start()

    # Tìm cổng trống bắt đầu từ 8502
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
    refresh_sec = st.slider("Chu kỳ cập nhật mượt (giây)", min_value=1, max_value=15, value=5)
    candle_limit = st.slider("Số nến tải tối đa", min_value=50, max_value=400, value=150, step=50)
    show_vwap = st.checkbox("Hiện đường VWAP", value=True)

    st.divider()
    if st.button("🗑️ Xóa lịch sử SQLite", use_container_width=True):
        clear_db()
        st.rerun()


# 6. KHU VỰC 1: Header + 5 Thẻ giá Live (chạy độc lập bằng fragment)
def render_live_tickers() -> None:
    vn_now = datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S • %d/%m/%Y")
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

# 7. KHU VỰC 2: Biểu đồ TradingView cập nhật ngầm KHÔNG NHÁY + Cảnh báo Flink
all_symbols = ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD"]
selected_symbol = st.radio(
    "Chọn cặp giao dịch:",
    options=all_symbols,
    horizontal=True,
    label_visibility="collapsed",
)

main_col, alert_col = st.columns([3.3, 1.1])

with main_col:
    # Biểu đồ TradingView Lightweight Charts chạy hoàn toàn trên trình duyệt, tự fetch mỗi N giây mà KHÔNG reload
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
        #chart {{ width: 100%; height: 470px; position: relative; }}
        #empty-msg {{
          position: absolute; inset: 0; display: flex;
          align-items: center; justify-content: center;
          color: #848e9c; font-size: 14px; z-index: 5;
          pointer-events: none;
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
          <span style="margin-left:auto; font-size:12px;">Tự cập nhật mỗi {refresh_sec}s </span>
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
          layout: {{
            background: {{ type: "solid", color: "#161a25" }},
            textColor: "#848e9c",
          }},
          grid: {{
            vertLines: {{ color: "#1f2636" }},
            horzLines: {{ color: "#1f2636" }},
          }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
          rightPriceScale: {{ borderColor: "#242b3d" }},
          timeScale: {{
            borderColor: "#242b3d",
            timeVisible: true,
            secondsVisible: true,
          }},
        }});

        const candleSeries = chart.addCandlestickSeries({{
          upColor: "#0ecb81",
          downColor: "#f6465d",
          borderUpColor: "#0ecb81",
          borderDownColor: "#f6465d",
          wickUpColor: "#0ecb81",
          wickDownColor: "#f6465d",
        }});
        candleSeries.priceScale().applyOptions({{
          scaleMargins: {{ top: 0.08, bottom: 0.24 }},
        }});

        const volumeSeries = chart.addHistogramSeries({{
          priceFormat: {{ type: "volume" }},
          priceScaleId: "",
        }});
        volumeSeries.priceScale().applyOptions({{
          scaleMargins: {{ top: 0.78, bottom: 0 }},
        }});

        const vwapSeries = SHOW_VWAP ? chart.addLineSeries({{
          color: "#38bdf8",
          lineWidth: 1.5,
          lineStyle: 2,
          priceLineVisible: false,
          lastValueVisible: false,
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
              // Chỉ chèn/cập nhật các nến mới nhất — hoàn toàn không nháy hay mất vị trí zoom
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

        // Tự co giãn khi đóng/mở sidebar
        new ResizeObserver(() => {{
          chart.applyOptions({{ width: container.clientWidth, height: container.clientHeight }});
        }}).observe(container);

        fetchAndUpdate();
        setInterval(fetchAndUpdate, REFRESH_MS);
      </script>
    </body>
    </html>
    """
    components.html(tv_html, height=520)

with alert_col:
    def render_alerts() -> None:
        st.markdown("#### 🚨 Cảnh báo từ Flink")
        df_a = load_dataframe(timeframe=timeframe, limit_per_symbol=100)
        if df_a.empty:
            st.caption("Đang chờ dữ liệu...")
            return
        alerts = df_a[df_a["is_alert"] == 1].sort_values("window_end", ascending=False).head(8)
        if alerts.empty:
            st.caption("Chưa có biến động vượt ngưỡng.")
        else:
            for _, a in alerts.iterrows():
                t_str = a["window_end"].strftime("%H:%M:%S")
                st.markdown(
                    f"""
                    <div class="alert-item">
                        <b>{a['symbol']}</b> • <span style="color:#f0b90b;">±{a['volatility_pct']:.2f}%</span><br/>
                        Giá: {fmt_price(a['close_price'])} | {t_str}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    alert_fragment = st.fragment(run_every=refresh_sec)(render_alerts)
    alert_fragment()

# 8. KHU VỰC 3: Phân tích đa coin (Cập nhật khi bấm nút để không làm giật màn hình)
st.divider()
ana_h1, ana_h2 = st.columns([4, 1])
with ana_h1:
    st.markdown("#### 📊 Phân tích đa đồng coin")
with ana_h2:
    if st.button("🔄 Cập nhật bảng phân tích", use_container_width=True):
        st.rerun()

df_all = load_dataframe(timeframe=timeframe, limit_per_symbol=candle_limit)
if not df_all.empty:
    symbols_present = sorted(df_all["symbol"].unique())
    overview_rows = []
    for sym in symbols_present:
        sub = df_all[df_all["symbol"] == sym].sort_values("window_end")
        last = sub.iloc[-1]
        prev_c = sub.iloc[-2]["close_price"] if len(sub) >= 2 else last["open_price"]
        pct = ((last["close_price"] - prev_c) / prev_c * 100.0) if prev_c else 0.0
        overview_rows.append(
            {
                "Mã": sym,
                "Đóng cửa": last["close_price"],
                "Biến động (%)": pct,
                "VWAP": last["vwap"],
                "Cao nhất": last["high_price"],
                "Thấp nhất": last["low_price"],
                "Biên độ (%)": last["volatility_pct"],
                "Khối lượng": last["total_volume"],
                "Giá trị (USD)": last["vwap"] * last["total_volume"],
                "Số GD": int(last["trade_count"]),
                "Cập nhật (VN)": last["window_end"].strftime("%H:%M:%S"),
            }
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 So sánh hiệu suất (%)", "🔥 Ma trận tương quan", "💰 Tỷ trọng dòng tiền (USD)", "📋 Bảng tổng quan"]
    )

    with tab1:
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
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            hovermode="x unified",
            yaxis=dict(ticksuffix="%", side="right", gridcolor="#1f2636"),
            xaxis=dict(gridcolor="#1f2636"),
        )
        st.plotly_chart(comp_fig, use_container_width=True, config={"displaylogo": False})

    with tab2:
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
                height=320,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(hm, use_container_width=True, config={"displaylogo": False})

    with tab3:
        ov_df = pd.DataFrame(overview_rows)
        pie = go.Figure(
            data=[
                go.Pie(
                    labels=ov_df["Mã"],
                    values=ov_df["Giá trị (USD)"],
                    hole=0.48,
                    textinfo="label+percent",
                )
            ]
        )
        pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161a25",
            plot_bgcolor="#161a25",
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(pie, use_container_width=True, config={"displaylogo": False})

    with tab4:
        ov_df = pd.DataFrame(overview_rows)
        st.dataframe(
            ov_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Đóng cửa": st.column_config.NumberColumn(format="$%.4f"),
                "Biến động (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                "VWAP": st.column_config.NumberColumn(format="$%.4f"),
                "Cao nhất": st.column_config.NumberColumn(format="$%.4f"),
                "Thấp nhất": st.column_config.NumberColumn(format="$%.4f"),
                "Biên độ (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Giá trị (USD)": st.column_config.NumberColumn(format="$%,.2f"),
            },
        )