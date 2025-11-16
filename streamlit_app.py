# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import warnings
from datetime import datetime
import base64
import threading
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Crypto Live Scanner", layout="wide", page_icon="Chart")

# ================================================================================
# CONFIG
# ================================================================================
CAPITAL_INR = 400
CAPITAL_USD = CAPITAL_INR / 83
RISK_PER_TRADE = 0.02
EXCHANGE_RATE = 83
REFRESH_INTERVAL = 30  # seconds

# Session state
if 'setups' not in st.session_state:
    st.session_state.setups = []
if 'last_scan' not in st.session_state:
    st.session_state.last_scan = None
if 'selected_symbol' not in st.session_state:
    st.session_state.selected_symbol = None
if 'live_chart_data' not in st.session_state:
    st.session_state.live_chart_data = pd.DataFrame()

# ================================================================================
# CLASSES (Same as before, slightly optimized)
# ================================================================================

class ExchangeScanner:
    def __init__(self):
        self.base_url = 'https://www.okx.com'

    def get_all_trading_pairs(self):
        url = f"{self.base_url}/api/v5/public/instruments"
        try:
            response = requests.get(url, params={'instType': 'SPOT'}, timeout=10)
            data = response.json()
            if data['code'] == '0':
                return [inst['instId'] for inst in data['data'] if inst['instId'].endswith('-USDT') and inst['state'] == 'live']
        except: pass
        return []

    def get_ticker(self, symbol):
        url = f"{self.base_url}/api/v5/market/ticker"
        try:
            response = requests.get(url, params={'instId': symbol}, timeout=5)
            data = response.json()
            if data['code'] == '0' and data['data']:
                t = data['data'][0]
                return {
                    'symbol': symbol,
                    'price': float(t['last']),
                    'volume_24h': float(t['volCcy24h']),
                    'change_24h': float(t['sodUtc0'])
                }
        except: pass
        return None

    def get_candles(self, symbol, bar='5m', limit=100):
        url = f"{self.base_url}/api/v5/market/candles"
        try:
            response = requests.get(url, params={'instId': symbol, 'bar': bar, 'limit': limit}, timeout=5)
            data = response.json()
            if data['code'] == '0' and data['data']:
                df = pd.DataFrame(data['data'], columns=['ts', 'open', 'high', 'low', 'close', 'vol', 'volCcy', 'volCcyQuote', 'confirm'])
                df['time'] = pd.to_datetime(df['ts'].astype(int), unit='ms')
                for col in ['open', 'high', 'low', 'close', 'vol']:
                    df[col] = df[col].astype(float)
                return df[['time', 'open', 'high', 'low', 'close', 'vol']].sort_values('time').reset_index(drop=True)
        except: pass
        return pd.DataFrame()

# Technical Analyzer (same)
class TechnicalAnalyzer:
    @staticmethod
    def analyze(df):
        df = df.copy()
        df['body'] = df['close'] - df['open']
        df['body_pct'] = df['body'] / (df['open'] + 1e-9)
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        df['buy_volume'] = np.where(df['body_pct'] > 0,
            df['vol'] * (0.5 + df['body_pct'].clip(0, 0.5)),
            df['vol'] * (0.5 - abs(df['body_pct']).clip(0, 0.5)))
        df['sell_volume'] = df['vol'] - df['buy_volume']
        df['delta'] = df['buy_volume'] - df['sell_volume']
        df['delta_pct'] = df['delta'] / (df['vol'] + 1e-9)
        df['cvd'] = df['delta'].cumsum()
        for p in [9, 20, 50]: df[f'ema_{p}'] = df['close'].ewm(span=p, adjust=False).mean()
        df['volume_ma'] = df['vol'].rolling(20).mean()
        df['trend_short'] = np.where(df['close'] > df['ema_20'], 1, np.where(df['close'] < df['ema_20'], -1, 0))
        df['rsi'] = TechnicalAnalyzer.calculate_rsi(df['close'])
        df['atr'] = TechnicalAnalyzer.calculate_atr(df)
        df['atr_pct'] = df['atr'] / df['close']
        df['volume_spike'] = df['vol'] / (df['volume_ma'] + 1e-9)
        df['cvd_slope'] = df['cvd'].diff(5)
        return df

    @staticmethod
    def calculate_rsi(s, p=14):
        d = s.diff()
        g = d.where(d > 0, 0).rolling(p).mean()
        l = -d.where(d < 0, 0).rolling(p).mean()
        return 100 - (100 / (1 + g / (l + 1e-9)))

    @staticmethod
    def calculate_atr(df, p=14):
        hl = df['high'] - df['low']
        hc = abs(df['high'] - df['close'].shift())
        lc = abs(df['low'] - df['close'].shift())
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.rolling(p).mean()

# Smart Money & Setup (same logic)
class SmartMoneyDetector:
    @staticmethod
    def detect(df):
        results = {'liquidity_grabs': [], 'order_blocks': []}
        for i in range(100, len(df)):
            c = df.iloc[i]
            rl = df.iloc[i-50:i-10]['low'].min()
            rh = df.iloc[i-50:i-10]['high'].max()
            if c['low'] <= rl * 0.9995 and c['close'] > c['open'] and c['lower_wick'] > abs(c['body']) * 2:
                results['liquidity_grabs'].append({'index': i, 'type': 'BULLISH', 'swept_level': rl})
            if c['high'] >= rh * 1.0005 and c['close'] < c['open'] and c['upper_wick'] > abs(c['body']) * 2:
                results['liquidity_grabs'].append({'index': i, 'type': 'BEARISH', 'swept_level': rh})
        for i in range(20, len(df)):
            c, p = df.iloc[i], df.iloc[i-1]
            if p['close'] < p['open'] and c['close'] > c['open'] and c['close'] > p['high'] and p['vol'] > df.iloc[i-10:i]['vol'].mean():
                results['order_blocks'].append({'index': i, 'type': 'BULLISH', 'top': p['high'], 'bottom': p['low']})
            elif p['close'] > p['open'] and c['close'] < c['open'] and c['close'] < p['low'] and p['vol'] > df.iloc[i-10:i]['vol'].mean():
                results['order_blocks'].append({'index': i, 'type': 'BEARISH', 'top': p['high'], 'bottom': p['low']})
        return results

class SetupDetector:
    def __init__(self, symbol, df_5m, ticker):
        self.symbol = symbol
        self.df_5m = df_5m
        self.ticker = ticker
        self.setups = []

    def find_all_setups(self):
        if len(self.df_5m) == 0: return []
        current = self.df_5m.iloc[-1]
        sm = SmartMoneyDetector.detect(self.df_5m)
        recent_liq = [x for x in sm['liquidity_grabs'] if x['index'] >= len(self.df_5m) - 10]
        recent_ob = [x for x in sm['order_blocks'] if x['index'] >= len(self.df_5m) - 20]

        if recent_liq and recent_ob:
            liq, ob = recent_liq[-1], recent_ob[-1]
            if liq['type'] == ob['type'] == 'BULLISH':
                entry = current['close']
                stop = ob['bottom'] * 0.995
                target = entry + (entry - stop) * 2.5
                self._add('Smart Money Reversal', 'LONG', 'VERY HIGH', entry, stop, target, current, liq, ob)
            elif liq['type'] == ob['type'] == 'BEARISH':
                entry = current['close']
                stop = ob['top'] * 1.005
                target = entry - (stop - entry) * 2.5
                self._add('Smart Money Reversal', 'SHORT', 'VERY HIGH', entry, stop, target, current, liq, ob)
        return self.setups

    def _add(self, typ, dir, conf, entry, stop, target, current, liq=None, ob=None):
        if (dir == 'LONG' and (target <= entry or stop >= entry)) or (dir == 'SHORT' and (target >= entry or stop <= entry)):
            return
        rr = abs(target - entry) / (abs(entry - stop) + 1e-9)
        vol = current['atr_pct']
        lev = 10 if vol < 0.02 else 7 if vol < 0.05 else 5
        risk_amt = CAPITAL_USD * RISK_PER_TRADE
        pos_size = risk_amt / (abs(entry - stop) / entry)
        cap_use = pos_size / lev
        reasons = [
            f"Liq grab @ ${liq['swept_level']:.4f}",
            f"{liq['type'].lower()} OB ${ob['bottom']:.4f}",
            f"Delta {current['delta_pct']*100:.1f}%"
        ] if liq and ob else []

        self.setups.append({
            'symbol': self.symbol.replace('-USDT', ''),
            'type': typ,
            'direction': dir,
            'confidence': conf,
            'entry': entry,
            'stop_loss': stop,
            'take_profit': target,
            'risk_reward': round(rr, 2),
            'reasons': reasons,
            'current_price': self.ticker['price'],
            'change_24h': self.ticker['change_24h'],
            'leverage': lev,
            'capital_inr': round(cap_use * EXCHANGE_RATE, 2),
            'max_loss_inr': round(risk_amt * EXCHANGE_RATE, 2),
        })

# ================================================================================
# LIVE CHART FUNCTION
# ================================================================================

def update_live_chart(symbol):
    scanner = ExchangeScanner()
    df = scanner.get_candles(symbol, '5m', 100)
    if len(df) > 0:
        df = TechnicalAnalyzer.analyze(df)
        st.session_state.live_chart_data = df
        st.session_state.selected_symbol = symbol.replace('-USDT', '')

def plot_live_chart():
    df = st.session_state.live_chart_data
    if df.empty or st.session_state.selected_symbol is None:
        st.info("Select a setup to view live chart.")
        return

    symbol = st.session_state.selected_symbol
    setup = next((s for s in st.session_state.setups if s['symbol'] == symbol), None)
    current_price = df['close'].iloc[-1]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=(f"{symbol} Live 5m", "Volume", "RSI"),
                        row_heights=[0.6, 0.2, 0.2],
                        vertical_spacing=0.05)

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df['time'],
        open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        name="Price"
    ), row=1, col=1)

    # EMA20
    fig.add_trace(go.Scatter(x=df['time'], y=df['ema_20'], line=dict(color='orange', width=1), name="EMA20"), row=1, col=1)

    # Entry, SL, TP
    if setup:
        colors = {'LONG': 'green', 'SHORT': 'red'}
        dir_mult = 1 if setup['direction'] == 'LONG' else -1
        fig.add_hline(y=setup['entry'], line_dash="solid", line_color=colors[setup['direction']], annotation_text=" ENTRY", row=1, col=1)
        fig.add_hline(y=setup['stop_loss'], line_dash="dash", line_color="red", annotation_text=" SL", row=1, col=1)
        fig.add_hline(y=setup['take_profit'], line_dash="dot", line_color="lime", annotation_text=" TP", row=1, col=1)

    # Volume
    fig.add_trace(go.Bar(x=df['time'], y=df['vol'], name="Volume", marker_color='rgba(100,100,255,0.5)'), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=df['time'], y=df['rsi'], line=dict(color='purple'), name="RSI"), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

    fig.update_layout(height=800, title_text=f"Live Chart: {symbol} | Price: ${current_price:.6f}",
                      xaxis_rangeslider_visible=False, template="plotly_dark")
    fig.update_xaxes(title_text="Time", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)

# ================================================================================
# SCANNER FUNCTION
# ================================================================================

def run_scan():
    scanner = ExchangeScanner()
    all_pairs = scanner.get_all_trading_pairs()
    if not all_pairs:
        st.error("No pairs found.")
        return

    tickers = [scanner.get_ticker(s) for s in all_pairs[:100] if scanner.get_ticker(s)]
    df_tickers = pd.DataFrame(tickers).sort_values('volume_24h', ascending=False)
    top_coins = df_tickers.head(30)['symbol'].tolist()

    setups = []
    progress = st.progress(0)
    for i, sym in enumerate(top_coins):
        try:
            df_5m = TechnicalAnalyzer.analyze(scanner.get_candles(sym, '5m', 200))
            ticker = scanner.get_ticker(sym)
            if len(df_5m) > 0 and ticker:
                detector = SetupDetector(sym, df_5m, ticker)
                setups.extend(detector.find_all_setups())
        except: pass
        progress.progress((i+1)/len(top_coins))
    progress.empty()

    conf_map = {'VERY HIGH': 4, 'HIGH': 3, 'MEDIUM': 2}
    if setups:
        df = pd.DataFrame(setups)
        df['conf_score'] = df['confidence'].map(conf_map)
        df = df.sort_values(['conf_score', 'risk_reward'], ascending=[False, False]).drop('conf_score', axis=1)
        st.session_state.setups = df.to_dict('records')
        st.session_state.last_scan = datetime.now().strftime("%H:%M:%S")
    else:
        st.session_state.setups = []
        st.warning("No setups found.")

# ================================================================================
# AUTO REFRESH
# ================================================================================

def auto_refresh():
    while True:
        time.sleep(REFRESH_INTERVAL)
        if st.session_state.selected_symbol:
            sym = st.session_state.selected_symbol + "-USDT"
            update_live_chart(sym)
        st.rerun()

threading.Thread(target=auto_refresh, daemon=True).start()

# ================================================================================
# UI
# ================================================================================

st.title("Crypto Live Scanner with Entry/TP/SL")
st.markdown("**Real-time OKX scanner | 400 INR risk | Live charts with marked levels**")

col1, col2 = st.columns([1, 2])
with col1:
    st.metric("Capital", f"₹{CAPITAL_INR:,}")
    st.metric("Risk", f"{RISK_PER_TRADE*100}%", f"₹{CAPITAL_INR*RISK_PER_TRADE:.0f}")
    if st.session_state.last_scan:
        st.caption(f"Last scan: {st.session_state.last_scan}")

    if st.button("Scan Now", type="primary"):
        with st.spinner("Scanning..."):
            run_scan()
        st.success(f"Found {len(st.session_state.setups)} setups!")

    if st.session_state.setups:
        df = pd.DataFrame(st.session_state.setups)
        st.dataframe(df[['symbol', 'direction', 'confidence', 'entry', 'stop_loss', 'take_profit', 'risk_reward']].head(10),
                     use_container_width=True)

        # Select symbol
        symbols = df['symbol'].tolist()
        selected = st.selectbox("Select coin for live chart", [""] + symbols)
        if selected and selected != st.session_state.selected_symbol:
            st.session_state.selected_symbol = selected
            update_live_chart(selected + "-USDT")

with col2:
    plot_live_chart()

# Download
if st.session_state.setups:
    csv = pd.DataFrame(st.session_state.setups).to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="setups_{datetime.now().strftime("%H%M")}.csv">Download CSV</a>'
    st.markdown(href, unsafe_allow_html=True)
