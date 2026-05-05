"""
AI Crypto Trading Bot — Flask Backend (v2)
2-Class model (BUY/SELL) with confidence-gated HOLD.
Simulation includes trading fees and confidence threshold.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
import warnings
warnings.filterwarnings('ignore')

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ─── Load Historical Data ─────────────────────────────────────────────────────
print("[*] Loading historical signals…")
models_loaded = False
signals_df    = None
metadata      = {}

def load_historical():
    global models_loaded, signals_df, metadata
    try:
        sig_path  = os.path.join(MODEL_DIR, "signals.csv")
        meta_path = os.path.join(MODEL_DIR, "metadata.pkl")
        if not os.path.exists(sig_path):
            print("[!] signals.csv not found. Run train_model.py first.")
            return False
        signals_df = pd.read_csv(sig_path)
        signals_df['timestamp'] = pd.to_datetime(signals_df['timestamp'])
        metadata   = joblib.load(meta_path)
        models_loaded = True
        model_ver = metadata.get('model_version', 1)
        print(f"[*] Loaded {len(signals_df):,} rows. Model v{model_ver}")
        if 'profit_metrics' in metadata:
            pm = metadata['profit_metrics']
            print(f"[*] Test profit: {pm['total_return_pct']:+.2f}% | Win rate: {pm['win_rate_pct']:.1f}%")
        return True
    except Exception as e:
        print(f"[!] Error: {e}")
        return False

load_historical()

# ─── Live Feed ────────────────────────────────────────────────────────────────
live_feed = None

def start_live_feed():
    global live_feed
    try:
        from live_feed import BinanceLiveFeed
        live_feed = BinanceLiveFeed(MODEL_DIR)
        live_feed.start()
        print("[*] Live Binance feed started.")
    except Exception as e:
        print(f"[!] Live feed error: {e}")

import threading
threading.Thread(target=start_live_feed, daemon=True, name="LiveFeed").start()

# ─── Helpers ──────────────────────────────────────────────────────────────────
def safe_float(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    return float(val)

def fmt_candle(row):
    unix = int(pd.Timestamp(row['timestamp']).timestamp())
    return {"time": unix, "open": safe_float(row['open']), "high": safe_float(row['high']),
            "low": safe_float(row['low']), "close": safe_float(row['close']), "volume": safe_float(row['volume'])}

def fmt_signal(row):
    ts = row['timestamp']
    if pd.isna(ts):
        return None
    unix   = int(pd.Timestamp(ts).timestamp())
    signal = str(row['signal'])
    rf     = str(row.get('rf_signal',  signal))
    xgb    = str(row.get('xgb_signal', signal))
    lgb    = str(row.get('lgb_signal', signal))
    
    prob_buy  = safe_float(row.get('prob_buy',  0))
    prob_sell = safe_float(row.get('prob_sell', 0))
    
    return {
        "time": unix, "signal": signal,
        "confidence":    round(safe_float(row['confidence']), 4),
        "prob_buy":      round(prob_buy,  4),
        "prob_sell":     round(prob_sell, 4),
        "close":         safe_float(row['close']),
        "rf_signal":     rf, "xgb_signal": xgb, "lgb_signal": lgb,
        "agreement":     sum([rf == signal, xgb == signal, lgb == signal]),
        "true_signal":   str(row.get('true_signal', '')),
        "future_return": round(safe_float(row.get('future_return', 0)) * 100, 3),
    }

# ─── Basic Routes ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status")
def status():
    lf = live_feed.get_status() if live_feed else {}
    return jsonify({"models_loaded": models_loaded, "total_candles": len(signals_df) if signals_df is not None else 0,
                    "live_feed": lf, "live_connected": lf.get("connected", False),
                    "model_version": metadata.get('model_version', 1)})

@app.route("/api/candles")
def candles():
    if not models_loaded: return jsonify({"error": "Not ready"}), 503
    n = int(request.args.get("n", 500))
    return jsonify([fmt_candle(r) for _, r in signals_df.tail(n).iterrows()])

@app.route("/api/signals")
def signals():
    if not models_loaded: return jsonify({"error": "Not ready"}), 503
    n = int(request.args.get("n", 500))
    return jsonify([s for s in (fmt_signal(r) for _, r in signals_df.tail(n).iterrows()) if s])

@app.route("/api/predict/latest")
def predict_latest():
    if live_feed:
        p = live_feed.get_latest_prediction()
        if p: return jsonify(p)
    if not models_loaded: return jsonify({"error": "Not ready"}), 503
    return jsonify(fmt_signal(signals_df.iloc[-1]))

@app.route("/api/model/stats")
def model_stats():
    if not models_loaded: return jsonify({"error": "Not ready"}), 503
    sc = metadata.get('signal_counts', {}); total = sum(sc.values()) or 1
    pm = metadata.get('profit_metrics', {})
    conf_thresh = metadata.get('confidence_threshold', 0.60)
    trade_fee   = metadata.get('trade_fee', 0.001)
    
    return jsonify({
        "ensemble":      {"accuracy": round(metadata.get('ensemble_acc', 0), 4), "f1_macro": round(metadata.get('ensemble_f1', 0), 4)},
        "random_forest": {"accuracy": round(metadata.get('rf_acc',  0), 4), "f1_macro": round(metadata.get('rf_f1',  0), 4)},
        "xgboost":       {"accuracy": round(metadata.get('xgb_acc', 0), 4), "f1_macro": round(metadata.get('xgb_f1', 0), 4)},
        "lightgbm":      {"accuracy": round(metadata.get('lgb_acc', 0), 4), "f1_macro": round(metadata.get('lgb_f1', 0), 4)},
        "dataset": {"train_rows": metadata.get('train_rows', 0), "test_rows": metadata.get('test_rows', 0),
                    "feature_count": metadata.get('feature_count', 30), "lookahead_bars": metadata.get('lookahead', 5),
                    "confidence_threshold": f"{conf_thresh*100:.0f}%",
                    "trade_fee": f"{trade_fee*100:.2f}%"},
        "signal_distribution": {
            "BUY":  {"count": sc.get('BUY',  0), "pct": round(sc.get('BUY',  0)/total*100, 1)},
            "SELL": {"count": sc.get('SELL', 0), "pct": round(sc.get('SELL', 0)/total*100, 1)},
        },
        "profit_metrics": {
            "test_return_pct": pm.get('total_return_pct', 0),
            "test_trades":     pm.get('num_trades', 0),
            "test_win_rate":   pm.get('win_rate_pct', 0),
            "test_sharpe":     pm.get('sharpe', 0),
            "test_max_dd":     pm.get('max_drawdown_pct', 0),
            "test_profit_factor": pm.get('profit_factor', 0),
        },
        "model_version": metadata.get('model_version', 1),
    })

@app.route("/api/backtest")
def backtest():
    if not models_loaded: return jsonify({"error": "Not ready"}), 503
    n    = int(request.args.get("n", 5000))
    fee  = metadata.get('trade_fee', 0.001)
    conf_thresh = metadata.get('confidence_threshold', 0.60)
    
    df = signals_df.tail(n).reset_index(drop=True)
    trades = []; position = None; total_pnl = 0.0; wins = 0; losses = 0
    max_dd = 0.0; equity = 1.0; peak = 1.0
    
    for i, row in df.iterrows():
        sig   = row['signal']
        price = safe_float(row['close'])
        ts    = str(row['timestamp'])
        conf  = safe_float(row.get('confidence', 0))
        
        # Skip HOLD signals (low confidence)
        if sig == 'HOLD':
            continue
        
        if position is None and sig == 'BUY':
            position = {'entry': price * (1 + fee), 'entry_ts': ts, 'entry_idx': i,
                         'raw_entry': price}
        elif position is not None and sig == 'SELL':
            exit_price = price * (1 - fee)
            pnl = (exit_price - position['entry']) / position['entry']
            total_pnl += pnl
            equity *= (1 + pnl)
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
            if pnl > 0: wins += 1
            else: losses += 1
            trades.append({"entry_ts": position['entry_ts'], "exit_ts": ts,
                           "entry": round(position['raw_entry'], 2), "exit": round(price, 2),
                           "pnl_pct": round(pnl * 100, 3), "win": pnl > 0})
            position = None
    
    total_trades = wins + losses
    return jsonify({
        "summary": {"total_trades": total_trades, "wins": wins, "losses": losses,
                    "win_rate_pct": round(wins/total_trades*100 if total_trades else 0, 1),
                    "total_pnl_pct": round(total_pnl*100, 2), "final_equity": round(equity, 4),
                    "max_drawdown_pct": round(max_dd*100, 2),
                    "fee_per_trade": f"{fee*100:.2f}%"},
        "trades": trades[-50:],
    })

@app.route("/api/signal_history")
def signal_history():
    if not models_loaded: return jsonify({"error": "Not ready"}), 503
    n = int(request.args.get("n", 30))
    df = signals_df[signals_df['signal'] != 'HOLD'].tail(n)
    return jsonify([s for s in (fmt_signal(r) for _, r in df.iterrows()) if s])

# ─── Live Feed Routes ─────────────────────────────────────────────────────────

@app.route("/api/live/candle")
def live_candle():
    if not live_feed: return jsonify({"error": "Feed not available"}), 503
    c = live_feed.get_live_candle()
    return jsonify(c) if c else (jsonify({"error": "No candle yet"}), 404)

@app.route("/api/live/signal")
def live_signal():
    if not live_feed: return jsonify({"error": "Feed not available"}), 503
    p = live_feed.get_latest_prediction()
    return jsonify(p) if p else (jsonify({"error": "No prediction"}), 404)

@app.route("/api/live/candles")
def live_candles():
    if not live_feed: return jsonify({"error": "Feed not available"}), 503
    return jsonify(live_feed.get_live_candles(int(request.args.get("n", 300))))

@app.route("/api/live/poll")
def live_poll():
    out = {"live_connected": False, "candle": None, "signal": None}
    if live_feed:
        out["live_connected"] = live_feed.get_status().get("connected", False)
        out["candle"]  = live_feed.get_live_candle()
        out["signal"]  = live_feed.get_latest_prediction()
    return jsonify(out)

# ─── SIMULATION ───────────────────────────────────────────────────────────────

@app.route("/api/simulate", methods=["POST"])
def simulate():
    if not models_loaded:
        return jsonify({"error": "Models not loaded"}), 503

    data       = request.json or {}
    start_date = data.get("start_date", "")
    end_date   = data.get("end_date",   "")
    initial    = float(data.get("initial_amount", 10000))

    if not start_date or not end_date:
        return jsonify({"error": "start_date and end_date are required"}), 400

    try:
        start_ts = pd.Timestamp(start_date)
        end_ts   = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    except Exception:
        return jsonify({"error": "Invalid date format. Use YYYY-MM-DD"}), 400

    mask   = (signals_df['timestamp'] >= start_ts) & (signals_df['timestamp'] <= end_ts)
    sim_df = signals_df[mask].reset_index(drop=True)

    if len(sim_df) < 5:
        return jsonify({"error": f"Only {len(sim_df)} candles in range. Choose a wider period."}), 400

    # Trading fee from metadata
    fee = metadata.get('trade_fee', 0.001)
    conf_thresh = metadata.get('confidence_threshold', 0.60)

    # ── Run simulation with fees ──────────────────────────────────
    equity   = initial
    peak     = initial
    position = None
    trades   = []
    equity_curve = []
    max_dd   = 0.0
    total_fees_paid = 0.0

    for i, row in sim_df.iterrows():
        sig   = row['signal']
        price = safe_float(row['close'])
        ts    = row['timestamp']
        unix  = int(pd.Timestamp(ts).timestamp())
        conf  = safe_float(row.get('confidence', 0))

        if position is None:
            equity_curve.append({"time": unix, "value": round(equity, 2)})
            # Only enter on BUY (HOLD signals are skipped)
            if sig == 'BUY' and price > 0:
                entry_fee = equity * fee  # fee on entry
                total_fees_paid += entry_fee
                invest_amount = equity - entry_fee
                shares   = invest_amount / price
                position = {"entry": price, "entry_ts": str(ts), "entry_unix": unix,
                            "shares": shares, "entry_idx": i, "conf": conf,
                            "entry_fee": entry_fee}
        else:
            # Track unrealized equity
            cur_eq = position['shares'] * price
            equity_curve.append({"time": unix, "value": round(cur_eq, 2)})
            peak   = max(peak, cur_eq)
            dd     = (peak - cur_eq) / peak
            max_dd = max(max_dd, dd)

            # Exit on SELL signal
            if sig == 'SELL':
                gross_value = position['shares'] * price
                exit_fee    = gross_value * fee  # fee on exit
                total_fees_paid += exit_fee
                net_value   = gross_value - exit_fee
                
                pnl_pct = (net_value - equity) / equity if equity > 0 else 0
                pnl_abs = net_value - equity
                equity  = net_value

                trades.append({
                    "entry_ts":  position['entry_ts'],
                    "exit_ts":   str(ts),
                    "entry":     round(position['entry'], 2),
                    "exit":      round(price, 2),
                    "pnl_pct":   round(pnl_pct * 100, 3),
                    "pnl_abs":   round(pnl_abs, 2),
                    "win":       pnl_pct > 0,
                    "conf":      round(position['conf'] * 100, 1),
                    "hold_bars": i - position['entry_idx'],
                    "fees":      round(position['entry_fee'] + exit_fee, 2),
                })
                position = None

    # Close open position at last bar
    if position and len(sim_df) > 0:
        last_price = safe_float(sim_df.iloc[-1]['close'])
        gross_value = position['shares'] * last_price
        exit_fee    = gross_value * fee
        total_fees_paid += exit_fee
        net_value   = gross_value - exit_fee
        pnl_pct     = (net_value - equity) / equity if equity > 0 else 0
        equity      = net_value
        
        trades.append({
            "entry_ts": position['entry_ts'], "exit_ts": "(Still Open)",
            "entry": round(position['entry'], 2), "exit": round(last_price, 2),
            "pnl_pct": round(pnl_pct * 100, 3),
            "pnl_abs": round(net_value - initial, 2),
            "win": pnl_pct > 0, "conf": round(position['conf'] * 100, 1),
            "hold_bars": len(sim_df) - 1 - position['entry_idx'],
            "fees": round(position['entry_fee'] + exit_fee, 2),
            "open": True,
        })
        equity_curve.append({"time": int(pd.Timestamp(sim_df.iloc[-1]['timestamp']).timestamp()),
                              "value": round(equity, 2)})

    # ── Deduplicate equity curve ─────────────────────────────────
    seen = set(); deduped = []
    for e in equity_curve:
        if e['time'] not in seen:
            seen.add(e['time']); deduped.append(e)

    # ── Stats ────────────────────────────────────────────────────
    n_trades = len(trades)
    wins     = [t for t in trades if t['win']]
    losses_l = [t for t in trades if not t['win']]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0
    avg_win  = float(np.mean([t['pnl_pct'] for t in wins]))    if wins     else 0.0
    avg_loss = float(np.mean([t['pnl_pct'] for t in losses_l])) if losses_l else 0.0

    bh_entry   = safe_float(sim_df.iloc[0]['close'])
    bh_exit    = safe_float(sim_df.iloc[-1]['close'])
    bh_return  = (bh_exit - bh_entry) / bh_entry * 100 if bh_entry > 0 else 0.0
    total_ret  = (equity - initial) / initial * 100

    # Sharpe
    eq_vals = [e['value'] for e in deduped]
    if len(eq_vals) > 2:
        rets    = np.diff(eq_vals) / np.array(eq_vals[:-1])
        rets    = rets[np.isfinite(rets) & (rets != 0)]
        sharpe  = float(np.mean(rets) / np.std(rets) * np.sqrt(8760)) if len(rets) > 1 and np.std(rets) > 0 else 0.0
    else:
        sharpe = 0.0

    profit_factor = abs(sum(t['pnl_pct'] for t in wins) / sum(t['pnl_pct'] for t in losses_l)) if losses_l else float('inf')

    # Count HOLD periods
    hold_count = len(sim_df[sim_df['signal'] == 'HOLD'])
    buy_count  = len(sim_df[sim_df['signal'] == 'BUY'])
    sell_count = len(sim_df[sim_df['signal'] == 'SELL'])

    return jsonify({
        "stats": {
            "initial_capital":   round(initial, 2),
            "final_equity":      round(equity, 2),
            "total_return_pct":  round(total_ret, 2),
            "total_trades":      n_trades,
            "winning_trades":    len(wins),
            "losing_trades":     len(losses_l),
            "win_rate_pct":      round(win_rate * 100, 1),
            "avg_win_pct":       round(avg_win, 2),
            "avg_loss_pct":      round(avg_loss, 2),
            "max_drawdown_pct":  round(max_dd * 100, 2),
            "sharpe_ratio":      round(sharpe, 3),
            "profit_factor":     round(profit_factor, 2) if profit_factor != float('inf') else 999,
            "bh_return_pct":     round(bh_return, 2),
            "start_price":       round(bh_entry, 2),
            "end_price":         round(bh_exit,  2),
            "candles_in_range":  len(sim_df),
            "date_range_days":   max(1, len(sim_df) // 24),
            "total_fees_paid":   round(total_fees_paid, 2),
            "fee_rate":          f"{fee*100:.2f}%",
            "conf_threshold":    f"{conf_thresh*100:.0f}%",
            "signal_breakdown":  {"buy": buy_count, "sell": sell_count, "hold": hold_count},
        },
        "equity_curve": deduped,
        "trades":        trades,
    })

# ─── GEMINI CHATBOT ───────────────────────────────────────────────────────────

@app.route("/api/chat", methods=["POST"])
def chat():
    data    = request.json or {}
    message = data.get("message", "").strip()
    api_key = data.get("api_key", "").strip()

    if not message:
        return jsonify({"error": "Message is empty"}), 400
    if not api_key:
        return jsonify({"error": "Gemini API key is required"}), 400

    # Build live market context
    ctx        = {}
    hist_ctx   = {}

    if live_feed:
        pred = live_feed.get_latest_prediction()
        if pred: ctx = pred

    if not ctx and models_loaded and signals_df is not None:
        ctx = fmt_signal(signals_df.iloc[-1])

    if models_loaded:
        sc      = metadata.get('signal_counts', {}); total = sum(sc.values()) or 1
        pm      = metadata.get('profit_metrics', {})
        conf_thresh = metadata.get('confidence_threshold', 0.60)
        hist_ctx = {
            "model_accuracy":    f"{metadata.get('ensemble_acc', 0)*100:.1f}%",
            "buy_pct":           f"{sc.get('BUY', 0)/total*100:.1f}%",
            "sell_pct":          f"{sc.get('SELL', 0)/total*100:.1f}%",
            "test_return":       f"{pm.get('total_return_pct', 0):+.1f}%",
            "test_win_rate":     f"{pm.get('win_rate_pct', 0):.1f}%",
            "training_period":   "2018–2025",
            "feature_count":     metadata.get('feature_count', 30),
            "lookahead_bars":    metadata.get('lookahead', 5),
            "conf_threshold":    f"{conf_thresh*100:.0f}%",
        }

    price      = ctx.get("close",       0)
    signal     = ctx.get("signal",   "HOLD")
    confidence = ctx.get("confidence",  0)
    prob_buy   = ctx.get("prob_buy",    0)
    prob_sell  = ctx.get("prob_sell",   0)
    rf_sig     = ctx.get("rf_signal",  "—")
    xgb_sig    = ctx.get("xgb_signal", "—")
    lgb_sig    = ctx.get("lgb_signal", "—")
    agreement  = ctx.get("agreement",   0)

    signal_strength = "strong" if confidence > 0.70 else "moderate" if confidence > 0.55 else "weak"
    consensus_note  = "all 3 models agree" if agreement == 3 else f"{agreement}/3 models agree"
    
    hold_note = ""
    if signal == "HOLD":
        hold_note = f"\nNote: HOLD means the model's confidence ({confidence*100:.1f}%) is below the {hist_ctx.get('conf_threshold','60%')} threshold — it's not confident enough to recommend a trade."

    system_prompt = f"""You are CryptoSignal AI, an expert Bitcoin market analyst and AI trading assistant.
You are powered by a 2-class ensemble ML model (Random Forest + XGBoost + LightGBM) trained on 7 years of hourly BTC/USDT data (2018-2025).
The model predicts BUY or SELL direction. When confidence is below the threshold, HOLD is shown (no trade recommended).

LIVE MARKET DATA (Real-time from Binance):
- Bitcoin Price: ${price:,.2f} USDT
- AI Signal: {signal} ({signal_strength}, {confidence*100:.1f}% confidence)
- Model Consensus: {consensus_note} (RF={rf_sig}, XGB={xgb_sig}, LGB={lgb_sig})
- Direction Probability: BUY {prob_buy*100:.1f}% | SELL {prob_sell*100:.1f}%
{hold_note}

MODEL STATISTICS:
- Ensemble Accuracy: {hist_ctx.get("model_accuracy", "—")} on test data
- Test Period Return: {hist_ctx.get("test_return", "—")} | Win Rate: {hist_ctx.get("test_win_rate", "—")}
- Training Signal Distribution: BUY {hist_ctx.get("buy_pct","—")} | SELL {hist_ctx.get("sell_pct","—")}
- Confidence Threshold: {hist_ctx.get("conf_threshold","60%")} (below = HOLD)
- Training Period: {hist_ctx.get("training_period","2018-2025")} | Features: {hist_ctx.get("feature_count", 30)} technical indicators

RESPONSE RULES:
1. Be concise (3-5 sentences max unless the user asks for detail)
2. Always reference the current signal, confidence, and price in your answer
3. If signal is HOLD, explain it means the model isn't confident enough to recommend a trade
4. If confidence < 60%, clearly state the signal is weak/uncertain
5. If all 3 models agree, emphasize the strong consensus
6. Always end with: "⚠ This is AI analysis, not financial advice. Always do your own research."
7. Use plain text — no markdown headers, minimal bullets
8. Be conversational and clear, not robotic"""

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model    = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content(
            f"{system_prompt}\n\nUser question: {message}",
            generation_config={"temperature": 0.7, "max_output_tokens": 512}
        )
        return jsonify({
            "response":   response.text,
            "signal":     signal,
            "confidence": round(confidence * 100, 1),
            "price":      price,
        })
    except Exception as e:
        err = str(e)
        if "API_KEY" in err.upper() or "INVALID" in err.upper() or "401" in err:
            return jsonify({"error": "Invalid Gemini API key. Get one free at https://aistudio.google.com"}), 401
        if "quota" in err.lower() or "429" in err:
            return jsonify({"error": "Gemini rate limit hit. Please wait a moment."}), 429
        return jsonify({"error": f"Gemini error: {err[:200]}"}), 500

# ─── Date Range for UI ────────────────────────────────────────────────────────

@app.route("/api/date_range")
def date_range():
    """Return available date range from the historical signals."""
    if not models_loaded:
        return jsonify({"error": "Not ready"}), 503
    return jsonify({
        "min_date": signals_df['timestamp'].min().strftime('%Y-%m-%d'),
        "max_date": signals_df['timestamp'].max().strftime('%Y-%m-%d'),
    })

# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[*] Starting Flask on http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
