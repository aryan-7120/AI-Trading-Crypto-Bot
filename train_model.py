"""
AI Crypto Trading Bot - Model Training Script (v2)
Ensemble: Random Forest + XGBoost + LightGBM
Signal: BUY / SELL only (2-class). HOLD = low confidence at runtime.
Evaluation: Profit-based simulation on test set.
Labeling: ATR-adaptive thresholds with fee adjustment.
"""

import pandas as pd
import numpy as np
import os
import warnings
import joblib
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb

from features import build_features, extract_feature_matrix, FEATURE_COLS

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "btc_1h_data_2018_to_2025.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Config ───────────────────────────────────────────────────────────────────
LOOKAHEAD           = 5        # candles ahead to measure return
TRADE_FEE           = 0.001    # 0.1% per side (Binance taker)
CONFIDENCE_THRESHOLD = 0.60    # below this → HOLD (no trade)
TRAIN_RATIO         = 0.80
ATR_MULTIPLIER      = 1.5     # multiplier on rolling ATR for adaptive threshold

print("=" * 60)
print("  AI Crypto Trading Bot — Model Trainer v2")
print("  2-Class (BUY/SELL) + Profit-Based Evaluation")
print("=" * 60)

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
print("\n[1/8] Loading dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df['Open time'] = pd.to_datetime(df['Open time'].str.strip())
df = df.sort_values('Open time').reset_index(drop=True)

for col in ['Open', 'High', 'Low', 'Close', 'Volume',
            'Number of trades', 'Taker buy base asset volume',
            'Taker buy quote asset volume']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df.dropna(subset=['Open','High','Low','Close','Volume'], inplace=True)
print(f"    Loaded {len(df):,} rows  |  {df['Open time'].min()} to {df['Open time'].max()}")

# ─── 2. Feature Engineering ───────────────────────────────────────────────────
print("\n[2/8] Engineering features...")
df = build_features(df)
print(f"    Created {len(FEATURE_COLS)} features (reduced from 46)")

# ─── 3. ATR-Adaptive Signal Labeling (2-Class) ────────────────────────────────
print("\n[3/8] Labeling signals (2-class, ATR-adaptive)...")

c = df['Close']
h = df['High']
l = df['Low']

# Compute ATR-based adaptive threshold
atr_14 = df['atr_14'] if 'atr_14' in df.columns else df['atr_norm'] * c
atr_pct = atr_14 / c
# Rolling mean of ATR% over 24 hours, scaled by multiplier
adaptive_thresh = atr_pct.rolling(24, min_periods=1).mean() * ATR_MULTIPLIER
# Clip to reasonable bounds
adaptive_thresh = adaptive_thresh.clip(lower=0.005, upper=0.04)

# Future return
future_return = c.shift(-LOOKAHEAD) / c - 1
# Fee-adjusted return (round trip = 2 * fee)
net_return = future_return - 2 * TRADE_FEE

# Label: only BUY or SELL when net return exceeds adaptive threshold
conditions = [
    net_return > adaptive_thresh,
    net_return < -adaptive_thresh,
]
choices = ['BUY', 'SELL']
signal_labels = np.select(conditions, choices, default='')
df['signal'] = signal_labels
df['future_return'] = future_return
df['adaptive_thresh'] = adaptive_thresh

# Drop ambiguous (empty signal) rows — these are the "uncertain" periods
df_labeled = df[df['signal'] != ''].copy()
# Also drop rows with NaN features
df_labeled = df_labeled.dropna(subset=FEATURE_COLS, how='any')
# Remove last LOOKAHEAD rows (no future return available)
df_labeled = df_labeled.iloc[:-LOOKAHEAD] if len(df_labeled) > LOOKAHEAD else df_labeled

signal_counts = df_labeled['signal'].value_counts()
total_labeled = len(df_labeled)
total_original = len(df)
dropped_pct = (1 - total_labeled / total_original) * 100

print(f"    Total candles: {total_original:,}")
print(f"    Labeled (actionable): {total_labeled:,} ({100-dropped_pct:.1f}%)")
print(f"    Dropped (ambiguous): {total_original - total_labeled:,} ({dropped_pct:.1f}%)")
print(f"    BUY:  {signal_counts.get('BUY',  0):,}  ({signal_counts.get('BUY',  0)/total_labeled*100:.1f}%)")
print(f"    SELL: {signal_counts.get('SELL', 0):,}  ({signal_counts.get('SELL', 0)/total_labeled*100:.1f}%)")
print(f"    Avg adaptive threshold: {adaptive_thresh.mean()*100:.2f}%")
print(f"    Trade fee (per side): {TRADE_FEE*100:.2f}%")

# ─── 4. Prepare Features ──────────────────────────────────────────────────────
print("\n[4/8] Preparing train/test split...")

X = extract_feature_matrix(df_labeled, FEATURE_COLS)
y = df_labeled['signal']

le = LabelEncoder()
y_enc = le.fit_transform(y)

split_idx = int(len(X) * TRAIN_RATIO)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y_enc[:split_idx], y_enc[split_idx:]

# Get test prices and future returns for profit evaluation
test_indices = df_labeled.index[split_idx:]
test_prices  = df_labeled.loc[test_indices, 'Close'].values
test_returns = df_labeled.loc[test_indices, 'future_return'].values

# Scale
scaler = RobustScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Class weights for handling any residual imbalance
class_counts = np.bincount(y_train)
total_train  = len(y_train)
class_weights = {i: total_train / (len(class_counts) * count) for i, count in enumerate(class_counts)}
sample_weights = np.array([class_weights[y] for y in y_train])

print(f"    Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")
print(f"    Classes: {list(le.classes_)}")
print(f"    Class weights: { {le.classes_[k]: round(v, 2) for k, v in class_weights.items()} }")

# ─── 5. Train Models ──────────────────────────────────────────────────────────
print("\n[5/8] Training ensemble models...")

# Random Forest
print("    [RF]  Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=10,
    min_samples_leaf=15,
    min_samples_split=30,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train_sc, y_train)
rf_preds = rf.predict(X_test_sc)
rf_acc   = accuracy_score(y_test, rf_preds)
rf_f1    = f1_score(y_test, rf_preds, average='macro')
print(f"          Acc={rf_acc:.4f}  F1(macro)={rf_f1:.4f}")

# XGBoost  
print("    [XGB] Training XGBoost...")
# scale_pos_weight for imbalance
buy_idx  = list(le.classes_).index('BUY')
sell_idx = list(le.classes_).index('SELL')
spw = class_counts[buy_idx] / class_counts[sell_idx] if class_counts[sell_idx] > 0 else 1.0

xgb_clf = xgb.XGBClassifier(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.75,
    colsample_bytree=0.75,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=spw,
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42,
    n_jobs=-1,
)
xgb_clf.fit(X_train_sc, y_train,
            eval_set=[(X_test_sc, y_test)],
            verbose=False)
xgb_preds = xgb_clf.predict(X_test_sc)
xgb_acc   = accuracy_score(y_test, xgb_preds)
xgb_f1    = f1_score(y_test, xgb_preds, average='macro')
print(f"          Acc={xgb_acc:.4f}  F1(macro)={xgb_f1:.4f}")

# LightGBM
print("    [LGB] Training LightGBM...")
lgb_clf = lgb.LGBMClassifier(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=48,
    max_depth=5,
    subsample=0.75,
    colsample_bytree=0.75,
    reg_alpha=0.1,
    reg_lambda=1.0,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
lgb_clf.fit(X_train_sc, y_train,
            eval_set=[(X_test_sc, y_test)])
lgb_preds = lgb_clf.predict(X_test_sc)
lgb_acc   = accuracy_score(y_test, lgb_preds)
lgb_f1    = f1_score(y_test, lgb_preds, average='macro')
print(f"          Acc={lgb_acc:.4f}  F1(macro)={lgb_f1:.4f}")

# ─── 6. Ensemble + Profit Evaluation ──────────────────────────────────────────
print("\n[6/8] Building ensemble + profit-based evaluation...")

rf_proba  = rf.predict_proba(X_test_sc)
xgb_proba = xgb_clf.predict_proba(X_test_sc)
lgb_proba = lgb_clf.predict_proba(X_test_sc)

# Weighted average
ensemble_proba = 0.30 * rf_proba + 0.35 * xgb_proba + 0.35 * lgb_proba
ensemble_preds = np.argmax(ensemble_proba, axis=1)
ensemble_conf  = ensemble_proba.max(axis=1)
ens_acc  = accuracy_score(y_test, ensemble_preds)
ens_f1   = f1_score(y_test, ensemble_preds, average='macro')

# Classification metrics
print(f"\n  +{'-'*50}+")
print(f"  |  {'MODEL':<22} {'ACCURACY':>10} {'F1 MACRO':>10}   |")
print(f"  +{'-'*50}+")
print(f"  |  {'Random Forest':<22} {rf_acc:>10.4f} {rf_f1:>10.4f}   |")
print(f"  |  {'XGBoost':<22} {xgb_acc:>10.4f} {xgb_f1:>10.4f}   |")
print(f"  |  {'LightGBM':<22} {lgb_acc:>10.4f} {lgb_f1:>10.4f}   |")
print(f"  +{'-'*50}+")
print(f"  |  {'ENSEMBLE (Voting)':<22} {ens_acc:>10.4f} {ens_f1:>10.4f}   |")
print(f"  +{'-'*50}+")

print(f"\n  Classification Report (Ensemble):")
print(classification_report(y_test, ensemble_preds, target_names=le.classes_))

# ─── Profit-Based Evaluation (THE KEY METRIC) ─────────────────────────────────
def simulate_profit(predictions, confidences, prices, label_encoder,
                     fee=TRADE_FEE, conf_threshold=CONFIDENCE_THRESHOLD):
    """Simulate trading on test set using model predictions."""
    classes = list(label_encoder.classes_)
    equity = 1.0
    position = None  # None = flat, 'long' = holding
    entry_price = 0
    trades = []
    peak = 1.0
    max_dd = 0.0
    
    for i in range(len(predictions)):
        pred_class = classes[predictions[i]]
        conf = confidences[i]
        price = prices[i]
        
        # Skip low-confidence predictions (HOLD)
        if conf < conf_threshold:
            continue
        
        if pred_class == 'BUY' and position is None:
            position = 'long'
            entry_price = price * (1 + fee)  # pay entry fee
            
        elif pred_class == 'SELL' and position == 'long':
            exit_price = price * (1 - fee)   # pay exit fee
            pnl = exit_price / entry_price - 1
            equity *= (1 + pnl)
            trades.append(pnl)
            
            peak = max(peak, equity)
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
            
            position = None
    
    # Close open position at last price
    if position == 'long' and len(prices) > 0:
        exit_price = prices[-1] * (1 - fee)
        pnl = exit_price / entry_price - 1
        equity *= (1 + pnl)
        trades.append(pnl)
    
    wins   = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]
    
    # Sharpe ratio (annualized from hourly)
    if len(trades) > 1:
        trade_rets = np.array(trades)
        sharpe = np.mean(trade_rets) / (np.std(trade_rets) + 1e-8) * np.sqrt(len(trades))
    else:
        sharpe = 0.0
    
    return {
        'total_return_pct':  round((equity - 1) * 100, 2),
        'final_equity':      round(equity, 4),
        'num_trades':        len(trades),
        'win_rate_pct':      round(len(wins) / max(len(trades), 1) * 100, 1),
        'avg_win_pct':       round(np.mean(wins) * 100, 2) if wins else 0.0,
        'avg_loss_pct':      round(np.mean(losses) * 100, 2) if losses else 0.0,
        'max_drawdown_pct':  round(max_dd * 100, 2),
        'sharpe':            round(sharpe, 3),
        'profit_factor':     round(abs(sum(wins)) / (abs(sum(losses)) + 1e-8), 2) if losses else 999.0,
        'signals_traded':    len(trades),
        'signals_held':      sum(1 for c in confidences if c < conf_threshold),
    }

profit_metrics = simulate_profit(ensemble_preds, ensemble_conf, test_prices, le)

print(f"\n  +{'-'*56}+")
print(f"  |  PROFIT-BASED EVALUATION (conf > {CONFIDENCE_THRESHOLD*100:.0f}%)               |")
print(f"  +{'-'*56}+")
print(f"  |  Total Return:    {profit_metrics['total_return_pct']:>8.2f}%                     |")
print(f"  |  Trades:          {profit_metrics['num_trades']:>8d}                       |")
print(f"  |  Win Rate:        {profit_metrics['win_rate_pct']:>8.1f}%                     |")
print(f"  |  Avg Win:         {profit_metrics['avg_win_pct']:>8.2f}%                     |")
print(f"  |  Avg Loss:        {profit_metrics['avg_loss_pct']:>8.2f}%                     |")
print(f"  |  Max Drawdown:    {profit_metrics['max_drawdown_pct']:>8.2f}%                     |")
print(f"  |  Sharpe:          {profit_metrics['sharpe']:>8.3f}                      |")
print(f"  |  Profit Factor:   {profit_metrics['profit_factor']:>8.2f}                      |")
print(f"  |  Signals HOLDed:  {profit_metrics['signals_held']:>8d} (low confidence)     |")
print(f"  +{'-'*56}+")

# Try different confidence thresholds
print(f"\n  Confidence Threshold Sensitivity:")
for thresh in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
    pm = simulate_profit(ensemble_preds, ensemble_conf, test_prices, le, conf_threshold=thresh)
    flag = " <-- SELECTED" if thresh == CONFIDENCE_THRESHOLD else ""
    print(f"    {thresh*100:.0f}%: Return={pm['total_return_pct']:>7.2f}%  Trades={pm['num_trades']:>4d}  WinRate={pm['win_rate_pct']:>5.1f}%  Sharpe={pm['sharpe']:>6.3f}{flag}")

# ─── 7. Feature Importance ────────────────────────────────────────────────────
print("\n[7/8] Feature importance analysis...")
feat_imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
print(f"\n  Top 15 Features (Random Forest):")
for feat, imp in feat_imp.head(15).items():
    bar = '#' * int(imp * 200)
    print(f"    {feat:<28} {imp:.4f} {bar}")

# ─── 8. Save Models ───────────────────────────────────────────────────────────
print("\n[8/8] Saving models...")

joblib.dump(rf,      os.path.join(MODEL_DIR, "rf_model.pkl"))
joblib.dump(xgb_clf, os.path.join(MODEL_DIR, "xgb_model.pkl"))
joblib.dump(lgb_clf, os.path.join(MODEL_DIR, "lgbm_model.pkl"))
joblib.dump(scaler,  os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(le,      os.path.join(MODEL_DIR, "label_encoder.pkl"))
joblib.dump(FEATURE_COLS, os.path.join(MODEL_DIR, "feature_cols.pkl"))

# Save metadata with profit metrics
metadata = {
    'rf_acc':      rf_acc,  'rf_f1':      rf_f1,
    'xgb_acc':     xgb_acc, 'xgb_f1':     xgb_f1,
    'lgb_acc':     lgb_acc, 'lgb_f1':     lgb_f1,
    'ensemble_acc': ens_acc, 'ensemble_f1': ens_f1,
    'train_rows':  len(X_train),
    'test_rows':   len(X_test),
    'feature_count': len(FEATURE_COLS),
    'lookahead':   LOOKAHEAD,
    'trade_fee':   TRADE_FEE,
    'confidence_threshold': CONFIDENCE_THRESHOLD,
    'atr_multiplier': ATR_MULTIPLIER,
    'classes':     list(le.classes_),
    'signal_counts': signal_counts.to_dict(),
    'profit_metrics': profit_metrics,
    'model_version': 2,
}
joblib.dump(metadata, os.path.join(MODEL_DIR, "metadata.pkl"))

# Pre-compute signals for the full ORIGINAL dataset (including non-labeled rows)
print("\n  Pre-computing signals for all candles...")

# We need features for ALL candles, not just labeled ones
X_all = extract_feature_matrix(df, FEATURE_COLS)
X_all_sc = scaler.transform(X_all)

rf_proba_all  = rf.predict_proba(X_all_sc)
xgb_proba_all = xgb_clf.predict_proba(X_all_sc)
lgb_proba_all = lgb_clf.predict_proba(X_all_sc)
ens_proba_all = 0.30 * rf_proba_all + 0.35 * xgb_proba_all + 0.35 * lgb_proba_all
ens_preds_all = np.argmax(ens_proba_all, axis=1)
ens_conf_all  = ens_proba_all.max(axis=1)

# Derive display signal: if confidence < threshold → HOLD
display_signals = []
for i in range(len(ens_preds_all)):
    if ens_conf_all[i] >= CONFIDENCE_THRESHOLD:
        display_signals.append(le.inverse_transform([ens_preds_all[i]])[0])
    else:
        display_signals.append('HOLD')
display_signals = np.array(display_signals)

# Individual model display signals
rf_preds_all  = np.argmax(rf_proba_all, axis=1)
xgb_preds_all = np.argmax(xgb_proba_all, axis=1)
lgb_preds_all = np.argmax(lgb_proba_all, axis=1)
rf_conf_all   = rf_proba_all.max(axis=1)
xgb_conf_all  = xgb_proba_all.max(axis=1)
lgb_conf_all  = lgb_proba_all.max(axis=1)

def model_display_signal(preds, confs, le, threshold):
    signals = []
    for i in range(len(preds)):
        if confs[i] >= threshold:
            signals.append(le.inverse_transform([preds[i]])[0])
        else:
            signals.append('HOLD')
    return signals

buy_class_idx  = list(le.classes_).index('BUY')
sell_class_idx = list(le.classes_).index('SELL')

signals_df = pd.DataFrame({
    'timestamp':  df['Open time'].values,
    'open':       df['Open'].values,
    'high':       df['High'].values,
    'low':        df['Low'].values,
    'close':      df['Close'].values,
    'volume':     df['Volume'].values,
    'signal':     display_signals,
    'raw_signal': le.inverse_transform(ens_preds_all),  # without confidence filter
    'confidence': ens_conf_all,
    'prob_buy':   ens_proba_all[:, buy_class_idx],
    'prob_sell':  ens_proba_all[:, sell_class_idx],
    'rf_signal':  model_display_signal(rf_preds_all, rf_conf_all, le, CONFIDENCE_THRESHOLD),
    'xgb_signal': model_display_signal(xgb_preds_all, xgb_conf_all, le, CONFIDENCE_THRESHOLD),
    'lgb_signal': model_display_signal(lgb_preds_all, lgb_conf_all, le, CONFIDENCE_THRESHOLD),
    'future_return': df['future_return'].values if 'future_return' in df.columns else 0,
})
signals_df.to_csv(os.path.join(MODEL_DIR, "signals.csv"), index=False)

# Display signal distribution
sig_dist = pd.Series(display_signals).value_counts()
print(f"    Display signals: BUY={sig_dist.get('BUY',0):,}  SELL={sig_dist.get('SELL',0):,}  HOLD(low-conf)={sig_dist.get('HOLD',0):,}")

print(f"\n    Models   -> {MODEL_DIR}")
print(f"    Signals  -> {os.path.join(MODEL_DIR, 'signals.csv')}")
print(f"\n{'='*60}")
print(f"  Training complete!")
print(f"  Ensemble Accuracy = {ens_acc:.4f}")
print(f"  Test Profit = {profit_metrics['total_return_pct']:+.2f}% ({profit_metrics['num_trades']} trades)")
print(f"  Win Rate = {profit_metrics['win_rate_pct']:.1f}%  |  Sharpe = {profit_metrics['sharpe']:.3f}")
print(f"{'='*60}\n")
