"""
features.py — Shared Feature Engineering Module (v2)
Reduced to 30 high-value, low-redundancy features.
Used by both train_model.py and live_feed.py.
"""

import numpy as np
import pandas as pd

# ── The canonical ordered feature list (must match training) ──────────────────
FEATURE_COLS = [
    # Trend (7)
    'ema_9_21_cross', 'ema_21_50_cross',
    'price_vs_ema21', 'price_vs_ema50', 'price_vs_ema200',
    'macd_hist', 'macd_cross',
    # Momentum (5)
    'rsi_14', 'stoch_k', 'stoch_cross',
    'williams_r', 'cci',
    # Volatility (5)
    'atr_norm', 'bb_pct_b', 'bb_width',
    'price_range', 'vol_regime',
    # Volume (4)
    'obv_signal', 'vol_ratio', 'taker_buy_ratio', 'price_vs_vwap',
    # Returns (2)
    'return_1h', 'return_24h',
    # Rolling stats (2)
    'vol_20', 'skew_20',
    # Candle patterns (2) — only highest-signal ones
    'hammer', 'bearish_engulf',
    # Time (4)
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    # New regime / strength (2)
    'trend_strength', 'momentum_divergence',
]

# ── Indicator helpers ─────────────────────────────────────────────────────────

def _ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def _rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def _atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()

def _stochastic(high, low, close, k_period=14, d_period=3):
    low_min  = low.rolling(k_period).min()
    high_max = high.rolling(k_period).max()
    k = 100 * (close - low_min) / (high_max - low_min + 1e-8)
    d = k.rolling(d_period).mean()
    return k, d

def _obv(close, volume):
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()

def _vwap(high, low, close, volume):
    tp  = (high + low + close) / 3
    cum_vol = volume.cumsum()
    return (tp * volume).cumsum() / cum_vol.replace(0, np.nan)

def _bollinger(close, period=20, num_std=2):
    mid   = close.rolling(period).mean()
    std   = close.rolling(period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    pct_b = (close - lower) / (upper - lower + 1e-8)
    width = (upper - lower) / mid.replace(0, np.nan)
    return upper, mid, lower, pct_b, width

def _cci(high, low, close, period=20):
    tp    = (high + low + close) / 3
    tp_ma = tp.rolling(period).mean()
    mad   = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
    return (tp - tp_ma) / (0.015 * mad + 1e-8)

def _williams_r(high, low, close, period=14):
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100 * (hh - close) / (hh - ll + 1e-8)

def _adx(high, low, close, period=14):
    """Average Directional Index — measures trend strength regardless of direction."""
    plus_dm  = high.diff()
    minus_dm = -low.diff()
    plus_dm  = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    
    atr_val = _atr(high, low, close, period)
    plus_di  = 100 * _ema(plus_dm, period) / atr_val.replace(0, np.nan)
    minus_di = 100 * _ema(minus_dm, period) / atr_val.replace(0, np.nan)
    
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    adx = _ema(dx, period)
    return adx

# ── Main feature builder ──────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input df must have columns:
        Open, High, Low, Close, Volume,
        (optionally) Taker buy base asset volume, Open time
    Returns df with all FEATURE_COLS added.
    """
    df = df.copy()

    # Ensure numeric
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    h = df['High']
    l = df['Low']
    c = df['Close']
    o = df['Open']
    v = df['Volume']

    # If taker buy volume not present, use 50% of volume as proxy
    if 'Taker buy base asset volume' in df.columns:
        taker = pd.to_numeric(df['Taker buy base asset volume'], errors='coerce').fillna(v * 0.5)
    else:
        taker = v * 0.5

    # ── Trend ──────────────────────────────────────────────────────
    df['ema_9']   = _ema(c, 9)
    df['ema_21']  = _ema(c, 21)
    df['ema_50']  = _ema(c, 50)
    df['ema_200'] = _ema(c, 200)
    df['ema_9_21_cross']  = np.where(df['ema_9']  > df['ema_21'],  1, -1)
    df['ema_21_50_cross'] = np.where(df['ema_21'] > df['ema_50'],  1, -1)
    df['price_vs_ema21']  = (c - df['ema_21'])  / df['ema_21'].replace(0, np.nan)
    df['price_vs_ema50']  = (c - df['ema_50'])  / df['ema_50'].replace(0, np.nan)
    df['price_vs_ema200'] = (c - df['ema_200']) / df['ema_200'].replace(0, np.nan)

    # ── MACD ───────────────────────────────────────────────────────
    ema12 = _ema(c, 12)
    ema26 = _ema(c, 26)
    macd_line       = ema12 - ema26
    macd_signal     = _ema(macd_line, 9)
    df['macd_hist']  = macd_line - macd_signal
    df['macd_cross'] = np.where(macd_line > macd_signal, 1, -1)

    # ── Momentum ───────────────────────────────────────────────────
    df['rsi_14']      = _rsi(c, 14)
    df['stoch_k'], _  = _stochastic(h, l, c)
    df['stoch_cross'] = np.where(df['stoch_k'] > _stochastic(h, l, c)[1], 1, -1)
    df['williams_r']  = _williams_r(h, l, c)
    df['cci']         = _cci(h, l, c)

    # ── Volatility ─────────────────────────────────────────────────
    df['atr_14']   = _atr(h, l, c, 14)
    df['atr_norm'] = df['atr_14'] / c.replace(0, np.nan)
    _, _, _, bb_pct, bb_w = _bollinger(c)
    df['bb_pct_b']   = bb_pct
    df['bb_width']   = bb_w
    df['price_range'] = (h - l) / c.replace(0, np.nan)
    
    # Volatility regime: short-term vol / long-term vol
    log_ret = np.log(c / c.shift(1))
    vol_short = log_ret.rolling(50).std()
    vol_long  = log_ret.rolling(200).std()
    df['vol_regime'] = (vol_short / vol_long.replace(0, np.nan)).fillna(1.0)

    # ── Volume ─────────────────────────────────────────────────────
    obv_val          = _obv(c, v)
    obv_ema          = _ema(obv_val, 21)
    df['obv_signal']  = np.where(obv_val > obv_ema, 1, -1)
    df['vol_sma20']   = v.rolling(20).mean()
    df['vol_ratio']   = v / df['vol_sma20'].replace(0, np.nan)
    df['taker_buy_ratio'] = taker / v.replace(0, np.nan)
    vwap_val          = _vwap(h, l, c, v)
    df['price_vs_vwap'] = (c - vwap_val) / vwap_val.replace(0, np.nan)

    # ── Returns ────────────────────────────────────────────────────
    df['return_1h']  = c.pct_change(1)
    df['return_24h'] = c.pct_change(24)
    df['log_return'] = log_ret
    df['vol_20']     = df['log_return'].rolling(20).std() * np.sqrt(20)
    df['skew_20']    = df['log_return'].rolling(20).skew()

    # ── Candle patterns (only high-signal ones) ────────────────────
    candle_body    = (c - o).abs() / c.replace(0, np.nan)
    lower_shadow   = (pd.concat([o, c], axis=1).min(axis=1) - l) / c.replace(0, np.nan)
    df['hammer']       = ((lower_shadow > 2 * candle_body) & (candle_body > 0)).astype(int)
    df['bearish_engulf'] = ((c < o) & (c.shift(1) > o.shift(1)) &
                             (c < o.shift(1)) & (o > c.shift(1))).astype(int)

    # ── Time features ──────────────────────────────────────────────
    if 'Open time' in df.columns:
        ts = pd.to_datetime(df['Open time'])
    else:
        ts = pd.to_datetime(df.index)
    hour      = ts.dt.hour
    dayofweek = ts.dt.dayofweek
    df['hour_sin']  = np.sin(2 * np.pi * hour / 24)
    df['hour_cos']  = np.cos(2 * np.pi * hour / 24)
    df['dow_sin']   = np.sin(2 * np.pi * dayofweek / 7)
    df['dow_cos']   = np.cos(2 * np.pi * dayofweek / 7)

    # ── New: Trend Strength (ADX) ──────────────────────────────────
    df['trend_strength'] = _adx(h, l, c, 14)

    # ── New: Momentum Divergence ───────────────────────────────────
    # Price making new highs but RSI declining = bearish divergence (negative)
    # Price making new lows but RSI rising = bullish divergence (positive)
    price_slope = c.rolling(14).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0, raw=True)
    rsi_slope   = df['rsi_14'].rolling(14).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0, raw=True)
    # Normalize slopes before comparing
    price_slope_norm = price_slope / c.replace(0, np.nan)
    rsi_slope_norm   = rsi_slope / 100.0
    df['momentum_divergence'] = rsi_slope_norm - price_slope_norm

    return df


def extract_feature_matrix(df: pd.DataFrame, feature_cols=None) -> pd.DataFrame:
    """
    After build_features(), extract only the FEATURE_COLS columns,
    replacing inf/nan with 0.
    """
    cols = feature_cols or FEATURE_COLS
    X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    return X
