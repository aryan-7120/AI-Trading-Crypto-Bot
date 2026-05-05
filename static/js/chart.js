/* ═══════════════════════════════════════════════════════════
   CryptoSignal AI — Live Chart & Dashboard Logic (v2)
   2-Class Model: BUY/SELL with confidence-gated HOLD
   ═══════════════════════════════════════════════════════════ */

'use strict';

// ─── State ────────────────────────────────────────────────
const STATE = {
  mode:           'live',    // 'live' | 'hist'
  histN:          500,
  showEma:        true,
  showSignals:    true,
  tableFilter:    'all',

  // live data
  liveCandles:    [],
  liveSignal:     null,
  prevSignal:     null,
  liveConnected:  false,
  lastPollTs:     0,

  // historical
  histCandles:    [],
  histSignals:    [],
  histHistory:    [],

  // chart refs
  chart:          null,
  volChart:       null,
  candleSeries:   null,
  volSeries:      null,
  ema21:          null,
  ema50:          null,
};

// ─── Chart Init ───────────────────────────────────────────
function initCharts() {
  const chartEl = document.getElementById('chart-container');
  const volEl   = document.getElementById('volume-container');

  const baseOpts = {
    layout: {
      background: { type: 'solid', color: '#050A14' },
      textColor:  '#94A3B8',
      fontFamily: 'JetBrains Mono',
      fontSize:   11,
    },
    grid: {
      vertLines: { color: 'rgba(59,130,246,0.05)' },
      horzLines: { color: 'rgba(59,130,246,0.05)' },
    },
    crosshair: {
      vertLine: { color: 'rgba(59,130,246,0.5)', width: 1, style: 1 },
      horzLine: { color: 'rgba(59,130,246,0.5)', width: 1, style: 1 },
    },
    timeScale: {
      borderColor:   'rgba(59,130,246,0.18)',
      timeVisible:   true,
      secondsVisible: false,
      fixLeftEdge:   true,
      fixRightEdge:  true,
    },
    rightPriceScale: { borderColor: 'rgba(59,130,246,0.18)' },
    handleScroll: { vertTouchDrag: false },
  };

  STATE.chart = LightweightCharts.createChart(chartEl, {
    ...baseOpts,
    width:  chartEl.clientWidth,
    height: chartEl.clientHeight,
  });

  STATE.candleSeries = STATE.chart.addCandlestickSeries({
    upColor:         '#10B981', downColor:      '#EF4444',
    borderUpColor:   '#10B981', borderDownColor:'#EF4444',
    wickUpColor:     '#10B981', wickDownColor:  '#EF4444',
  });

  STATE.ema21 = STATE.chart.addLineSeries({
    color: '#F59E0B', lineWidth: 1.5,
    priceLineVisible: false, lastValueVisible: false,
  });
  STATE.ema50 = STATE.chart.addLineSeries({
    color: '#8B5CF6', lineWidth: 1.5,
    priceLineVisible: false, lastValueVisible: false,
  });

  // Volume sub-chart
  STATE.volChart = LightweightCharts.createChart(volEl, {
    ...baseOpts,
    width:  volEl.clientWidth,
    height: volEl.clientHeight,
    rightPriceScale: {
      scaleMargins: { top: 0.1, bottom: 0 },
      borderColor: 'rgba(59,130,246,0.18)',
    },
    timeScale: { ...baseOpts.timeScale, visible: false },
  });

  STATE.volSeries = STATE.volChart.addHistogramSeries({
    color: '#3B82F618', priceFormat: { type: 'volume' },
  });

  // Sync scroll
  STATE.chart.timeScale().subscribeVisibleLogicalRangeChange(r => {
    if (r) STATE.volChart.timeScale().setVisibleLogicalRange(r);
  });
  STATE.volChart.timeScale().subscribeVisibleLogicalRangeChange(r => {
    if (r) STATE.chart.timeScale().setVisibleLogicalRange(r);
  });

  // Resize observer
  new ResizeObserver(() => {
    STATE.chart.applyOptions({ width: chartEl.clientWidth, height: chartEl.clientHeight });
    STATE.volChart.applyOptions({ width: volEl.clientWidth, height: volEl.clientHeight });
  }).observe(chartEl);

  // Crosshair price update
  STATE.chart.subscribeCrosshairMove(p => {
    if (!p?.seriesData) return;
    const c = p.seriesData.get(STATE.candleSeries);
    if (!c) return;
    document.getElementById('hdr-price').textContent = '$' + fmt(c.close);
  });
}

// ─── EMA ──────────────────────────────────────────────────
function calcEma(data, period) {
  const result = [];
  let sum = 0;
  const k = 2 / (period + 1);
  for (let i = 0; i < data.length; i++) {
    if (i < period - 1) { sum += data[i].close; continue; }
    if (i === period - 1) {
      sum += data[i].close;
      result.push({ time: data[i].time, value: sum / period });
    } else {
      const prev = result[result.length - 1].value;
      result.push({ time: data[i].time, value: data[i].close * k + prev * (1 - k) });
    }
  }
  return result;
}

// ─── Render candles to chart ───────────────────────────────
function renderCandles(candles) {
  if (!candles || !candles.length) return;

  // Sort by time (safety)
  const sorted = [...candles].sort((a, b) => a.time - b.time);

  // Deduplicate by time
  const deduped = [];
  const seen = new Set();
  for (const c of sorted) {
    if (!seen.has(c.time)) { seen.add(c.time); deduped.push(c); }
  }

  STATE.candleSeries.setData(deduped);

  // Volume
  const vol = deduped.map(c => ({
    time:  c.time,
    value: c.volume,
    color: c.close >= c.open ? 'rgba(16,185,129,0.35)' : 'rgba(239,68,68,0.35)',
  }));
  STATE.volSeries.setData(vol);

  // EMAs
  if (STATE.showEma) {
    STATE.ema21.setData(calcEma(deduped, 21));
    STATE.ema50.setData(calcEma(deduped, 50));
  } else {
    STATE.ema21.setData([]);
    STATE.ema50.setData([]);
  }

  // Update header price from latest
  const last = deduped[deduped.length - 1];
  const prev = deduped[deduped.length - 2];
  if (last) {
    document.getElementById('hdr-price').textContent = '$' + fmt(last.close);
    document.getElementById('hdr-high').textContent  = 'H: $' + fmt(last.high);
    document.getElementById('hdr-low').textContent   = 'L: $' + fmt(last.low);
    if (prev) {
      const chg = (last.close - prev.close) / prev.close * 100;
      const el  = document.getElementById('hdr-change');
      el.textContent = (chg >= 0 ? '+' : '') + chg.toFixed(2) + '%';
      el.className   = 'price-change ' + (chg >= 0 ? 'up' : 'down');
    }
  }
}

// ─── Signal Markers ────────────────────────────────────────
function renderSignalMarkers(signals) {
  if (!STATE.showSignals || !signals || !signals.length) {
    STATE.candleSeries.setMarkers([]);
    return;
  }
  // Only show BUY and SELL markers (HOLD = no marker)
  const markers = signals
    .filter(s => s.signal === 'BUY' || s.signal === 'SELL')
    .map(s => ({
      time:     s.time,
      position: s.signal === 'BUY' ? 'belowBar' : 'aboveBar',
      color:    s.signal === 'BUY' ? '#10B981' : '#EF4444',
      shape:    s.signal === 'BUY' ? 'arrowUp'  : 'arrowDown',
      text:     `${s.signal === 'BUY' ? 'B' : 'S'} ${Math.round((s.confidence || 0) * 100)}%`,
      size: Math.max(0.4, Math.min(1.8, (s.confidence || 0.5) * 2)),
    }));
  STATE.candleSeries.setMarkers(markers);
}

// ─── Live Mode ─────────────────────────────────────────────
async function pollLive() {
  try {
    const [pollRes, candlesRes] = await Promise.all([
      fetch('/api/live/poll'),
      fetch('/api/live/candles?n=300'),
    ]);
    const poll    = await pollRes.json();
    const candles = await candlesRes.json();

    STATE.liveConnected = poll.live_connected;
    updateLiveBadge(poll.live_connected);

    // Update chart with live candles
    if (candles && candles.length > 0) {
      STATE.liveCandles = candles;
      renderCandles(candles);

      // Update live candle (last candle that may still be forming)
      const lc = poll.candle || candles[candles.length - 1];
      if (lc) updateTickerBar(lc, poll.signal);
    }

    // Update signal
    if (poll.signal) {
      const prevSig = STATE.liveSignal?.signal;
      STATE.liveSignal = poll.signal;
      updateSignalPanel(poll.signal);
      updateStatsSignal(poll.signal);

      // Flash + toast on signal change
      if (prevSig && prevSig !== poll.signal.signal) {
        flashSignal();
        if (poll.signal.signal !== 'HOLD') {
          showToast(
            `${poll.signal.signal === 'BUY' ? '🟢' : '🔴'} ${poll.signal.signal} signal — Conf: ${Math.round(poll.signal.confidence * 100)}%`,
            poll.signal.signal.toLowerCase()
          );
        }
      }
    }

    STATE.lastPollTs = Date.now();
  } catch (e) {
    updateLiveBadge(false);
    console.warn('Live poll error:', e.message);
  }
}

// ─── Historical Mode ───────────────────────────────────────
async function loadHistorical(n) {
  STATE.histN = n;
  try {
    const [cRes, sRes] = await Promise.all([
      fetch(`/api/candles?n=${n}`),
      fetch(`/api/signals?n=${n}`),
    ]);
    STATE.histCandles = await cRes.json();
    STATE.histSignals = await sRes.json();
    renderCandles(STATE.histCandles);
    renderSignalMarkers(STATE.histSignals);
  } catch (e) {
    console.warn('Historical load error:', e);
  }
}

// ─── Ticker Bar ────────────────────────────────────────────
function updateTickerBar(candle, signal) {
  set('tick-open',   '$' + fmt(candle.open));
  set('tick-high',   '$' + fmt(candle.high));
  set('tick-low',    '$' + fmt(candle.low));
  set('tick-close',  '$' + fmt(candle.close));
  set('tick-vol',    fmtVol(candle.volume));
  set('tick-trades', candle.trades ? candle.trades.toLocaleString() : '—');

  if (signal) {
    const sigEl = document.getElementById('tick-signal');
    sigEl.textContent = signal.signal;
    sigEl.style.color = sigColor(signal.signal);
    set('tick-conf', Math.round(signal.confidence * 100) + '%');
  }
  set('tick-updated', new Date().toLocaleTimeString('en-IN', { hour12: false }));
}

// ─── Signal Panel ──────────────────────────────────────────
function updateSignalPanel(s) {
  if (!s) return;
  const bigSig = document.getElementById('big-signal');
  bigSig.textContent = s.signal;
  bigSig.className   = 'big-signal ' + s.signal;

  // HOLD reason display
  const holdReason = document.getElementById('hold-reason');
  if (s.signal === 'HOLD') {
    const rawDir = (s.prob_buy || 0) > (s.prob_sell || 0) ? 'BUY' : 'SELL';
    holdReason.textContent = `Leaning ${rawDir} but confidence too low (${Math.round((s.confidence || 0)*100)}%)`;
    holdReason.style.display = 'block';
  } else {
    holdReason.style.display = 'none';
  }

  set('sig-price', '$' + fmt(s.close || s.price || 0));

  // Timestamp
  if (s.timestamp) {
    const d = new Date(s.timestamp);
    document.getElementById('sig-ts').textContent = isNaN(d) ? s.timestamp : d.toLocaleString('en-IN', { hour12: false });
  } else if (s.time) {
    document.getElementById('sig-ts').textContent = new Date(s.time * 1000).toLocaleString('en-IN', { hour12: false });
  }

  const confPct = Math.round((s.confidence || 0) * 100);
  document.getElementById('conf-bar').style.width   = confPct + '%';
  document.getElementById('conf-value').textContent = confPct + '%';

  setProbBar('prob-buy',  s.prob_buy  || 0);
  setProbBar('prob-sell', s.prob_sell || 0);

  setVote('vote-rf-val',  s.rf_signal);
  setVote('vote-xgb-val', s.xgb_signal);
  setVote('vote-lgb-val', s.lgb_signal);

  const pips = document.querySelectorAll('#agree-pips .pip');
  pips.forEach((p, i) => p.classList.toggle('active', i < (s.agreement || 0)));
}

function updateStatsSignal(s) {
  if (!s) return;
  const el = document.getElementById('stat-signal');
  el.textContent = s.signal;
  el.style.color = sigColor(s.signal);
  set('stat-conf', 'Confidence: ' + Math.round(s.confidence * 100) + '%');
}

function setProbBar(id, val) {
  const pct = Math.round(val * 100);
  document.getElementById(id + '-bar').style.width = pct + '%';
  document.getElementById(id + '-val').textContent  = pct + '%';
}

function setVote(id, sig) {
  const el = document.getElementById(id);
  el.textContent = sig || '—';
  el.className   = 'vote-badge ' + (sig || '');
}

function flashSignal() {
  const el = document.getElementById('big-signal');
  el.classList.remove('signal-flash');
  void el.offsetWidth;
  el.classList.add('signal-flash');
}

// ─── Model Stats ───────────────────────────────────────────
async function loadModelStats() {
  try {
    const data = await (await fetch('/api/model/stats')).json();
    const ens  = data.ensemble;
    const pm   = data.profit_metrics || {};
    
    // Test profit card (primary metric)
    const profitEl = document.getElementById('stat-profit');
    const testRet  = pm.test_return_pct || 0;
    profitEl.textContent = (testRet >= 0 ? '+' : '') + testRet + '%';
    profitEl.style.color = testRet >= 0 ? 'var(--green-light)' : 'var(--red-light)';
    set('stat-profit-detail', `Win Rate: ${pm.test_win_rate || 0}% | Sharpe: ${pm.test_sharpe || 0}`);
    
    set('stat-features', data.dataset.feature_count);
    set('stat-lookahead', `Conf: ${data.dataset.confidence_threshold || '60%'} | Fee: ${data.dataset.trade_fee || '0.10%'}`);

    setBar('rf',  data.random_forest.accuracy);
    setBar('xgb', data.xgboost.accuracy);
    setBar('lgb', data.lightgbm.accuracy);
    setBar('ens', ens.accuracy);

    const d = data.signal_distribution;
    setDist('buy',  d.BUY.pct);
    setDist('sell', d.SELL.pct);
    
    // Meta info
    const metaEl = document.getElementById('dist-meta');
    if (metaEl) {
      metaEl.innerHTML = `<span class="dist-meta-text">2-class model · HOLD = low confidence</span>`;
    }
  } catch (e) { console.warn('Stats error:', e); }
}

async function loadBacktest() {
  try {
    const data = await (await fetch('/api/backtest?n=5000')).json();
    const s    = data.summary;
    set('stat-winrate', s.win_rate_pct + '%');
    set('stat-trades', 'Trades: ' + s.total_trades);
    const el = document.getElementById('stat-pnl');
    el.textContent = (s.total_pnl_pct >= 0 ? '+' : '') + s.total_pnl_pct + '%';
    el.style.color = s.total_pnl_pct >= 0 ? 'var(--green-light)' : 'var(--red-light)';
    set('stat-drawdown', 'Max DD: ' + s.max_drawdown_pct + '%');
  } catch (e) { console.warn('Backtest error:', e); }
}

// ─── Signal History Table ──────────────────────────────────
async function loadSignalHistory() {
  try {
    STATE.histHistory = await (await fetch('/api/signal_history?n=50')).json();
    renderTable();
  } catch (e) { console.warn('History error:', e); }
}

function renderTable() {
  const tbody = document.getElementById('signal-table-body');
  const rows  = STATE.tableFilter === 'all'
    ? STATE.histHistory
    : STATE.histHistory.filter(s => s.signal === STATE.tableFilter);

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="9" class="loading-row">No signals found</td></tr>';
    return;
  }

  tbody.innerHTML = [...rows].reverse().map(s => {
    const ts = new Date(s.time * 1000).toLocaleString('en-IN', { hour12: false });
    const cp = Math.round(s.confidence * 100);
    const rc = s.future_return > 0 ? 'return-pos' : s.future_return < 0 ? 'return-neg' : 'return-neu';
    const ag = [0,1,2].map(i => `<span class="pip-mini${i < s.agreement ? ' on' : ''}"></span>`).join('');
    return `<tr>
      <td>${ts}</td>
      <td>$${fmt(s.close)}</td>
      <td><span class="sig-badge ${s.signal}">${s.signal}</span></td>
      <td><div class="conf-pill">
        <div class="conf-pill-bar"><div class="conf-pill-fill" style="width:${cp}%"></div></div>
        <span class="conf-pill-val">${cp}%</span>
      </div></td>
      <td><span class="sig-badge ${s.rf_signal}">${s.rf_signal}</span></td>
      <td><span class="sig-badge ${s.xgb_signal}">${s.xgb_signal}</span></td>
      <td><span class="sig-badge ${s.lgb_signal}">${s.lgb_signal}</span></td>
      <td><div class="agree-mini">${ag}</div></td>
      <td class="${rc}">${s.future_return > 0 ? '+' : ''}${s.future_return}%</td>
    </tr>`;
  }).join('');
}

// ─── Mode Switching ────────────────────────────────────────
function switchMode(mode) {
  STATE.mode = mode;
  document.getElementById('tab-live').classList.toggle('active', mode === 'live');
  document.getElementById('tab-hist').classList.toggle('active', mode === 'hist');
  document.getElementById('hist-selector').style.display = mode === 'hist' ? 'flex' : 'none';

  const label = document.getElementById('chart-mode-label');
  if (mode === 'live') {
    label.textContent = 'Live BTC/USDT · 1H';
    document.querySelector('.live-candle-legend').style.display = '';
    STATE.candleSeries.setMarkers([]);  // clear hist markers
    pollLive();
  } else {
    label.textContent = 'Historical BTC/USDT · 1H';
    document.querySelector('.live-candle-legend').style.display = 'none';
    loadHistorical(STATE.histN);
  }
}

// ─── Live Badge ────────────────────────────────────────────
function updateLiveBadge(connected) {
  STATE.liveConnected = connected;
  const badge = document.getElementById('live-badge');
  const text  = document.getElementById('live-text');
  if (connected) {
    badge.className = 'live-badge live';
    text.textContent = 'LIVE';
  } else {
    badge.className = 'live-badge connecting';
    text.textContent = 'Connecting…';
  }
}

// ─── Helpers ──────────────────────────────────────────────
function fmt(n) {
  if (!n && n !== 0) return '—';
  return parseFloat(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
function fmtVol(n) {
  if (!n) return '—';
  if (n >= 1e9) return (n/1e9).toFixed(2) + 'B';
  if (n >= 1e6) return (n/1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n/1e3).toFixed(2) + 'K';
  return n.toFixed(2);
}
function sigColor(s) {
  if (s === 'BUY')  return 'var(--green-light)';
  if (s === 'SELL') return 'var(--red-light)';
  return 'var(--text-muted)';  // HOLD = muted (idle)
}
function set(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}
function setBar(name, acc) {
  const pct = (acc * 100).toFixed(1);
  const bar = document.getElementById('bar-' + name);
  const val = document.getElementById('acc-' + name);
  if (bar) bar.style.width = pct + '%';
  if (val) val.textContent  = pct + '%';
}
function setDist(name, pct) {
  const bar = document.getElementById('dist-' + name);
  const val = document.getElementById('dist-' + name + '-val');
  if (bar) bar.style.width  = pct + '%';
  if (val) val.textContent = pct.toFixed(1) + '%';
}
function showToast(msg, type = 'info') {
  const tc = document.getElementById('toast-container');
  const t  = document.createElement('div');
  t.className   = 'toast ' + type;
  t.textContent = msg;
  tc.appendChild(t);
  setTimeout(() => t.remove(), 5000);
}

// ─── Controls ─────────────────────────────────────────────
function initControls() {
  document.querySelectorAll('.tf-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tf-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      loadHistorical(parseInt(btn.dataset.n));
    });
  });

  document.getElementById('toggle-ema').addEventListener('change', e => {
    STATE.showEma = e.target.checked;
    const candles = STATE.mode === 'live' ? STATE.liveCandles : STATE.histCandles;
    renderCandles(candles);
  });
  document.getElementById('toggle-signals').addEventListener('change', e => {
    STATE.showSignals = e.target.checked;
    if (STATE.mode === 'hist') renderSignalMarkers(STATE.histSignals);
    else STATE.candleSeries.setMarkers([]);
  });

  document.querySelectorAll('.filter-badge').forEach(b => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.filter-badge').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      STATE.tableFilter = b.dataset.filter;
      renderTable();
    });
  });
}

// ─── Polling ──────────────────────────────────────────────
function startPolling() {
  // Poll live data every 5s
  setInterval(() => {
    if (STATE.mode === 'live') pollLive();
  }, 5000);

  // Refresh signal history every 5 min
  setInterval(loadSignalHistory, 300000);
}

// ─── Boot ──────────────────────────────────────────────────
async function boot() {
  // Check if models are ready
  try {
    const status = await (await fetch('/api/status')).json();
    if (!status.models_loaded) {
      showToast('Models not found. Please run train_model.py first.', 'sell');
      return;
    }
  } catch (e) {
    showToast('Server offline', 'sell');
    return;
  }

  initCharts();
  initControls();

  // Load static data in parallel
  await Promise.all([
    loadModelStats(),
    loadBacktest(),
    loadSignalHistory(),
  ]);

  // Start in live mode
  await pollLive();
  startPolling();

  // Card stagger animations
  document.querySelectorAll('.stat-card').forEach((c, i) => {
    c.style.animationDelay = (i * 70) + 'ms';
  });

  showToast('2-class model active — BUY/SELL with confidence gating', 'info');
}

document.addEventListener('DOMContentLoaded', boot);
