"""
live_feed.py — Real-Time Binance BTC/USDT Live Feed (v2)
Fetches live 1H candlestick data via Binance REST + WebSocket
and runs the 2-class ensemble model with confidence-gated HOLD.
"""

import json
import time
import threading
import logging
import requests
import numpy as np
import pandas as pd
import joblib
import os
import websocket

from features import build_features, extract_feature_matrix, FEATURE_COLS

log = logging.getLogger("live_feed")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

BINANCE_REST = "https://api.binance.com/api/v3/klines"
BINANCE_WS   = "wss://stream.binance.com:9443/ws/btcusdt@kline_1h"
SYMBOL       = "BTCUSDT"
INTERVAL     = "1h"
HIST_LIMIT   = 350   # need 200+ for EMA-200, extra buffer


class BinanceLiveFeed:
    def __init__(self, model_dir: str):
        self.model_dir   = model_dir
        self.lock        = threading.Lock()

        # Models
        self.rf          = None
        self.xgb         = None
        self.lgb         = None
        self.scaler      = None
        self.le          = None
        self.feature_cols = FEATURE_COLS
        self.confidence_threshold = 0.60  # default, updated from metadata

        # Live state
        self.historical_df    = None       # DataFrame of closed 1H candles
        self.live_candle      = None       # dict: current forming candle (raw)
        self.last_prediction  = None       # dict: latest model output
        self.last_closed_pred = None       # prediction on last fully-closed candle
        self.connection_ok    = False
        self.last_update_ts   = None
        self.ws               = None
        self._ws_thread       = None
        self._running         = False

        self._load_models()

    # ── Model Loading ─────────────────────────────────────────────────────────

    def _load_models(self):
        try:
            self.rf     = joblib.load(os.path.join(self.model_dir, "rf_model.pkl"))
            self.xgb    = joblib.load(os.path.join(self.model_dir, "xgb_model.pkl"))
            self.lgb    = joblib.load(os.path.join(self.model_dir, "lgbm_model.pkl"))
            self.scaler = joblib.load(os.path.join(self.model_dir, "scaler.pkl"))
            self.le     = joblib.load(os.path.join(self.model_dir, "label_encoder.pkl"))
            
            # Load confidence threshold from metadata
            meta_path = os.path.join(self.model_dir, "metadata.pkl")
            if os.path.exists(meta_path):
                metadata = joblib.load(meta_path)
                self.confidence_threshold = metadata.get('confidence_threshold', 0.60)
                log.info(f"Confidence threshold: {self.confidence_threshold:.0%}")
            
            log.info(f"Models loaded. Classes: {list(self.le.classes_)}")
        except Exception as e:
            log.error(f"Failed to load models: {e}")

    # ── Binance REST: Historical Candles ─────────────────────────────────────

    def fetch_historical(self, limit=HIST_LIMIT) -> pd.DataFrame:
        """Fetch last `limit` closed 1H candles from Binance REST API."""
        try:
            resp = requests.get(BINANCE_REST, params={
                "symbol":   SYMBOL,
                "interval": INTERVAL,
                "limit":    limit + 1,   # +1 because last row is still open
            }, timeout=10)
            resp.raise_for_status()
            raw = resp.json()

            # Exclude the last row (currently forming candle)
            closed = raw[:-1]
            cols = [
                "Open time", "Open", "High", "Low", "Close", "Volume",
                "Close time", "Quote asset volume", "Number of trades",
                "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore"
            ]
            df = pd.DataFrame(closed, columns=cols)
            df["Open time"]  = pd.to_datetime(df["Open time"],  unit="ms")
            df["Close time"] = pd.to_datetime(df["Close time"], unit="ms")
            for col in ["Open", "High", "Low", "Close", "Volume",
                        "Taker buy base asset volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            log.info(f"Fetched {len(df)} historical candles. Latest: {df['Open time'].iloc[-1]}")
            return df
        except Exception as e:
            log.error(f"REST fetch failed: {e}")
            return None

    # ── Prediction ────────────────────────────────────────────────────────────

    def _predict_from_df(self, df: pd.DataFrame) -> dict | None:
        """Run 2-class ensemble prediction on the last row of `df`."""
        if df is None or len(df) < 50:
            return None
        try:
            featured = build_features(df)
            X = extract_feature_matrix(featured, self.feature_cols)
            if X.empty:
                return None

            X_last = X.iloc[[-1]]   # only predict on latest row
            X_sc   = self.scaler.transform(X_last)

            rf_proba  = self.rf.predict_proba(X_sc)
            xgb_proba = self.xgb.predict_proba(X_sc)
            lgb_proba = self.lgb.predict_proba(X_sc)

            ens_proba = 0.30 * rf_proba + 0.35 * xgb_proba + 0.35 * lgb_proba
            pred_idx  = int(np.argmax(ens_proba[0]))
            raw_signal = self.le.inverse_transform([pred_idx])[0]
            confidence = float(ens_proba[0][pred_idx])

            # Confidence gating: below threshold → HOLD
            if confidence >= self.confidence_threshold:
                display_signal = raw_signal
            else:
                display_signal = 'HOLD'

            classes   = list(self.le.classes_)
            buy_idx   = classes.index('BUY')
            sell_idx  = classes.index('SELL')
            
            # Per-model signals with confidence gating
            def model_signal(proba):
                idx = int(np.argmax(proba[0]))
                sig = self.le.inverse_transform([idx])[0]
                conf = float(proba[0][idx])
                return sig if conf >= self.confidence_threshold else 'HOLD'
            
            rf_sig  = model_signal(rf_proba)
            xgb_sig = model_signal(xgb_proba)
            lgb_sig = model_signal(lgb_proba)
            agreement = sum([rf_sig == display_signal, xgb_sig == display_signal, lgb_sig == display_signal])

            last_row  = df.iloc[-1]
            ts        = last_row["Open time"] if "Open time" in df.columns else None
            unix_ts   = int(pd.Timestamp(ts).timestamp()) if ts is not None else int(time.time())

            return {
                "time":        unix_ts,
                "timestamp":   str(ts) if ts is not None else "",
                "signal":      display_signal,
                "raw_signal":  raw_signal,
                "confidence":  round(confidence, 4),
                "prob_buy":    round(float(ens_proba[0][buy_idx]),  4),
                "prob_sell":   round(float(ens_proba[0][sell_idx]), 4),
                "rf_signal":   rf_sig,
                "xgb_signal":  xgb_sig,
                "lgb_signal":  lgb_sig,
                "agreement":   agreement,
                "open":        float(last_row["Open"]),
                "high":        float(last_row["High"]),
                "low":         float(last_row["Low"]),
                "close":       float(last_row["Close"]),
                "volume":      float(last_row["Volume"]),
                "is_live":     True,
                "conf_threshold": self.confidence_threshold,
            }
        except Exception as e:
            log.error(f"Prediction failed: {e}")
            return None

    # ── WebSocket Callbacks ───────────────────────────────────────────────────

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
            k    = data.get("k", {})

            open_time_ms = k.get("t", 0)
            unix_ts      = open_time_ms // 1000

            candle = {
                "time":      unix_ts,
                "open":      float(k.get("o", 0)),
                "high":      float(k.get("h", 0)),
                "low":       float(k.get("l", 0)),
                "close":     float(k.get("c", 0)),
                "volume":    float(k.get("v", 0)),
                "trades":    int(k.get("n", 0)),
                "is_closed": bool(k.get("x", False)),
                "timestamp": str(pd.Timestamp(open_time_ms, unit="ms")),
            }

            with self.lock:
                self.live_candle   = candle
                self.last_update_ts = time.time()
                self.connection_ok  = True

            # On candle close: append to history and re-predict
            if candle["is_closed"]:
                self._append_and_predict(candle)
            else:
                # Predict on history + current forming candle
                self._predict_with_live(candle)

        except Exception as e:
            log.error(f"WS message error: {e}")

    def _on_error(self, ws, error):
        log.error(f"WS error: {error}")
        with self.lock:
            self.connection_ok = False

    def _on_close(self, ws, code, msg):
        log.warning(f"WS closed (code={code}). Reconnecting in 5s…")
        with self.lock:
            self.connection_ok = False
        time.sleep(5)
        if self._running:
            self._connect_ws()

    def _on_open(self, ws):
        log.info("Binance WebSocket connected.")
        with self.lock:
            self.connection_ok = True

    # ── Prediction Helpers ────────────────────────────────────────────────────

    def _append_and_predict(self, closed_candle: dict):
        """Append a newly-closed candle to history and run prediction."""
        try:
            new_row = pd.DataFrame([{
                "Open time": pd.Timestamp(closed_candle["time"], unit="s"),
                "Open":      closed_candle["open"],
                "High":      closed_candle["high"],
                "Low":       closed_candle["low"],
                "Close":     closed_candle["close"],
                "Volume":    closed_candle["volume"],
                "Taker buy base asset volume": closed_candle["volume"] * 0.5,
            }])
            with self.lock:
                if self.historical_df is not None:
                    self.historical_df = pd.concat(
                        [self.historical_df, new_row], ignore_index=True
                    ).tail(HIST_LIMIT)
                    result = self._predict_from_df(self.historical_df)
                    if result:
                        self.last_prediction  = result
                        self.last_closed_pred = result
                        log.info(f"[CLOSED CANDLE] Signal={result['signal']}  Conf={result['confidence']:.2%}  Price=${result['close']:,.2f}")
        except Exception as e:
            log.error(f"_append_and_predict error: {e}")

    def _predict_with_live(self, candle: dict):
        """Build a temp df with the live forming candle appended and predict."""
        try:
            with self.lock:
                if self.historical_df is None:
                    return
                live_row = pd.DataFrame([{
                    "Open time": pd.Timestamp(candle["time"], unit="s"),
                    "Open":      candle["open"],
                    "High":      candle["high"],
                    "Low":       candle["low"],
                    "Close":     candle["close"],
                    "Volume":    candle["volume"],
                    "Taker buy base asset volume": candle["volume"] * 0.5,
                }])
                temp_df = pd.concat(
                    [self.historical_df, live_row], ignore_index=True
                )
                result = self._predict_from_df(temp_df)
                if result:
                    self.last_prediction = result
        except Exception as e:
            log.error(f"_predict_with_live error: {e}")

    # ── WebSocket Connection ──────────────────────────────────────────────────

    def _connect_ws(self):
        self.ws = websocket.WebSocketApp(
            BINANCE_WS,
            on_open    = self._on_open,
            on_message = self._on_message,
            on_error   = self._on_error,
            on_close   = self._on_close,
        )
        self.ws.run_forever(ping_interval=20, ping_timeout=10)

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self):
        """Initialize historical data and start the WS thread."""
        log.info("Starting BinanceLiveFeed…")
        self._running = True

        # Fetch historical candles first
        df = self.fetch_historical()
        if df is not None:
            with self.lock:
                self.historical_df = df
            result = self._predict_from_df(df)
            with self.lock:
                self.last_prediction  = result
                self.last_closed_pred = result
            if result:
                log.info(f"Initial prediction: {result['signal']}  conf={result['confidence']:.2%}")

        # Start WS in background thread
        self._ws_thread = threading.Thread(target=self._connect_ws, daemon=True, name="BinanceWS")
        self._ws_thread.start()
        log.info("WebSocket thread started.")

    def stop(self):
        self._running = False
        if self.ws:
            self.ws.close()

    def get_live_candle(self) -> dict | None:
        with self.lock:
            return dict(self.live_candle) if self.live_candle else None

    def get_latest_prediction(self) -> dict | None:
        with self.lock:
            return dict(self.last_prediction) if self.last_prediction else None

    def get_live_candles(self, n=300) -> list[dict]:
        """Return historical candles + current live candle as list of OHLCV dicts."""
        with self.lock:
            df = self.historical_df
        if df is None:
            return []
        subset = df.tail(n)
        result = []
        for _, row in subset.iterrows():
            ts = row["Open time"]
            result.append({
                "time":   int(pd.Timestamp(ts).timestamp()),
                "open":   float(row["Open"]),
                "high":   float(row["High"]),
                "low":    float(row["Low"]),
                "close":  float(row["Close"]),
                "volume": float(row["Volume"]),
            })
        # Append live forming candle
        with self.lock:
            lc = self.live_candle
        if lc:
            result.append({
                "time":   lc["time"],
                "open":   lc["open"],
                "high":   lc["high"],
                "low":    lc["low"],
                "close":  lc["close"],
                "volume": lc["volume"],
                "is_live": True,
            })
        return result

    def get_status(self) -> dict:
        with self.lock:
            lag = time.time() - self.last_update_ts if self.last_update_ts else None
            return {
                "connected":       self.connection_ok,
                "hist_candles":    len(self.historical_df) if self.historical_df is not None else 0,
                "last_update_lag": round(lag, 1) if lag else None,
                "live_candle_ts":  self.live_candle.get("timestamp") if self.live_candle else None,
            }
