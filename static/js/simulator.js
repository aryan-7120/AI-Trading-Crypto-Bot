/* ═══════════════════════════════════════════════════════════
   Simulation Backtester — JS Module (v2)
   Includes trading fee display and signal breakdown
   ═══════════════════════════════════════════════════════════ */

'use strict';

let simChart      = null;
let simEquitySeries = null;
let simBhSeries    = null;

// ── Open/Close Modal ──────────────────────────────────────
function openSimModal() {
  const modal = document.getElementById('sim-modal');
  modal.classList.remove('hidden');
  document.body.style.overflow = 'hidden';
  loadDateRange();
}

function closeSimModal() {
  document.getElementById('sim-modal').classList.add('hidden');
  document.body.style.overflow = '';
}

// ── Load Available Date Range ─────────────────────────────
async function loadDateRange() {
  try {
    const res  = await fetch('/api/date_range');
    const data = await res.json();
    if (data.min_date) {
      const startEl = document.getElementById('sim-start');
      const endEl   = document.getElementById('sim-end');
      startEl.min = data.min_date;
      startEl.max = data.max_date;
      endEl.min   = data.min_date;
      endEl.max   = data.max_date;
      // Default: last 1 year
      const endDate   = new Date(data.max_date);
      const startDate = new Date(endDate);
      startDate.setFullYear(startDate.getFullYear() - 1);
      startEl.value = startDate.toISOString().split('T')[0];
      endEl.value   = data.max_date;
    }
  } catch {}
}

// ── Run Simulation ────────────────────────────────────────
async function runSimulation() {
  const startDate = document.getElementById('sim-start').value;
  const endDate   = document.getElementById('sim-end').value;
  const capital   = parseFloat(document.getElementById('sim-capital').value) || 10000;

  if (!startDate || !endDate) {
    showSimError('Please select start and end dates.');
    return;
  }
  if (new Date(startDate) >= new Date(endDate)) {
    showSimError('Start date must be before end date.');
    return;
  }

  const btn = document.getElementById('sim-run-btn');
  btn.textContent = '⏳ Simulating…';
  btn.disabled    = true;
  document.getElementById('sim-results').classList.add('hidden');
  document.getElementById('sim-error').classList.add('hidden');

  try {
    const res = await fetch('/api/simulate', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ start_date: startDate, end_date: endDate, initial_amount: capital }),
    });
    const data = await res.json();

    if (!res.ok) {
      showSimError(data.error || 'Simulation failed.');
      return;
    }

    renderSimResults(data, capital, startDate, endDate);
  } catch (e) {
    showSimError('Network error: ' + e.message);
  } finally {
    btn.textContent = '▶ Run Simulation';
    btn.disabled    = false;
  }
}

// ── Render Results ────────────────────────────────────────
function renderSimResults(data, capital, startDate, endDate) {
  const s = data.stats;
  const isProfit = s.total_return_pct >= 0;

  // Stats cards
  const stats = [
    { id: 'sim-s-capital',  val: '$' + s.initial_capital.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}), cls: '' },
    { id: 'sim-s-equity',   val: '$' + s.final_equity.toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}), cls: isProfit ? 'green' : 'red' },
    { id: 'sim-s-return',   val: (isProfit ? '+' : '') + s.total_return_pct + '%', cls: isProfit ? 'green' : 'red' },
    { id: 'sim-s-bh',       val: (s.bh_return_pct >= 0 ? '+' : '') + s.bh_return_pct + '%', cls: s.bh_return_pct >= 0 ? 'green' : 'red' },
    { id: 'sim-s-trades',   val: s.total_trades, cls: '' },
    { id: 'sim-s-winrate',  val: s.win_rate_pct + '%', cls: s.win_rate_pct >= 50 ? 'green' : 'red' },
    { id: 'sim-s-avgwin',   val: '+' + s.avg_win_pct + '%', cls: 'green' },
    { id: 'sim-s-avgloss',  val: s.avg_loss_pct + '%', cls: 'red' },
    { id: 'sim-s-maxdd',    val: s.max_drawdown_pct + '%', cls: 'red' },
    { id: 'sim-s-sharpe',   val: s.sharpe_ratio, cls: s.sharpe_ratio >= 1 ? 'green' : s.sharpe_ratio >= 0 ? 'amber' : 'red' },
    { id: 'sim-s-pf',       val: s.profit_factor === 999 ? '∞' : s.profit_factor, cls: s.profit_factor >= 1.5 ? 'green' : 'amber' },
    { id: 'sim-s-fees',     val: '$' + (s.total_fees_paid || 0).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}), cls: 'red' },
  ];

  stats.forEach(({ id, val, cls }) => {
    const el = document.getElementById(id);
    if (el) {
      el.textContent = val;
      el.className   = 'sim-stat-value ' + cls;
    }
  });

  // Fee note
  const feeNote = document.getElementById('sim-fee-note');
  if (feeNote) {
    feeNote.textContent = `(fee: ${s.fee_rate || '0.10%'} per side · conf: ${s.conf_threshold || '60%'})`;
  }

  // Signal breakdown
  const breakdown = document.getElementById('sim-signal-breakdown');
  if (breakdown && s.signal_breakdown) {
    const sb = s.signal_breakdown;
    const total = sb.buy + sb.sell + sb.hold;
    breakdown.innerHTML = `
      <div class="breakdown-row">
        <span class="breakdown-item"><span class="sig-badge BUY">BUY</span> ${sb.buy} (${(sb.buy/total*100).toFixed(1)}%)</span>
        <span class="breakdown-item"><span class="sig-badge SELL">SELL</span> ${sb.sell} (${(sb.sell/total*100).toFixed(1)}%)</span>
        <span class="breakdown-item"><span class="sig-badge HOLD">HOLD</span> ${sb.hold} (${(sb.hold/total*100).toFixed(1)}%)</span>
        <span class="breakdown-item muted">${total} candles · ${s.date_range_days} days</span>
      </div>`;
  }

  // Equity chart
  renderEquityChart(data.equity_curve, s.initial_capital);

  // Trades table
  renderTradesTable(data.trades);

  document.getElementById('sim-results').classList.remove('hidden');

  // Scroll results into view
  setTimeout(() => document.getElementById('sim-results').scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
}

// ── Equity Curve Chart ────────────────────────────────────
function renderEquityChart(equityCurve, initial) {
  const el = document.getElementById('sim-equity-chart');

  // Destroy old chart
  if (simChart) { simChart.remove(); simChart = null; }

  simChart = LightweightCharts.createChart(el, {
    width:  el.clientWidth,
    height: 220,
    layout: {
      background:  { type: 'solid', color: '#050A14' },
      textColor:   '#94A3B8',
      fontFamily:  'JetBrains Mono',
      fontSize:    10,
    },
    grid: {
      vertLines: { color: 'rgba(59,130,246,0.06)' },
      horzLines: { color: 'rgba(59,130,246,0.06)' },
    },
    crosshair: {
      vertLine: { color: 'rgba(59,130,246,0.4)', style: 1 },
      horzLine: { color: 'rgba(59,130,246,0.4)', style: 1 },
    },
    timeScale: { borderColor: 'rgba(59,130,246,0.18)', timeVisible: true },
    rightPriceScale: { borderColor: 'rgba(59,130,246,0.18)' },
  });

  // Equity line
  simEquitySeries = simChart.addAreaSeries({
    lineColor:   '#3B82F6',
    topColor:    'rgba(59,130,246,0.3)',
    bottomColor: 'rgba(59,130,246,0.02)',
    lineWidth:   2,
    priceLineVisible: false,
    lastValueVisible: true,
    crosshairMarkerVisible: true,
  });

  // Baseline (initial capital)
  const baselineSeries = simChart.addLineSeries({
    color:           'rgba(245,158,11,0.4)',
    lineWidth:       1,
    lineStyle:       2,
    priceLineVisible: false,
    lastValueVisible: false,
    title:           'Initial Capital',
  });

  if (equityCurve.length > 0) {
    simEquitySeries.setData(equityCurve);
    baselineSeries.setData([
      { time: equityCurve[0].time,                    value: initial },
      { time: equityCurve[equityCurve.length-1].time, value: initial },
    ]);
    simChart.timeScale().fitContent();
  }

  new ResizeObserver(() => {
    if (simChart) simChart.applyOptions({ width: el.clientWidth });
  }).observe(el);
}

// ── Trades Table ──────────────────────────────────────────
function renderTradesTable(trades) {
  const tbody = document.getElementById('sim-trades-tbody');
  if (!trades || !trades.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="loading-row">No trades in this period</td></tr>';
    return;
  }

  tbody.innerHTML = trades.map((t, i) => {
    const cls    = t.win ? 'return-pos' : 'return-neg';
    const pnlSign = t.pnl_pct >= 0 ? '+' : '';
    const absSign = t.pnl_abs >= 0 ? '+' : '';
    return `<tr>
      <td class="muted">#${trades.length - i}</td>
      <td class="mono">${fmtDateShort(t.entry_ts)}</td>
      <td class="mono">${t.exit_ts === '(Still Open)' ? '<span class="open-tag">OPEN</span>' : fmtDateShort(t.exit_ts)}</td>
      <td class="mono">$${fmtN(t.entry)}</td>
      <td class="mono">$${fmtN(t.exit)}</td>
      <td class="mono ${cls}">${pnlSign}${t.pnl_pct}%</td>
      <td class="mono ${cls}">${absSign}$${fmtN(Math.abs(t.pnl_abs))}</td>
      <td class="mono muted">${t.hold_bars}h</td>
    </tr>`;
  }).reverse().join('');
}

// ── Error display ─────────────────────────────────────────
function showSimError(msg) {
  const el = document.getElementById('sim-error');
  el.textContent = '⚠ ' + msg;
  el.classList.remove('hidden');
}

// ── Helpers ───────────────────────────────────────────────
function fmtN(n) {
  return parseFloat(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}
function fmtDateShort(s) {
  if (!s || s.includes('Open')) return s;
  try { return new Date(s).toLocaleDateString('en-IN', { day:'2-digit', month:'short', year:'2-digit', hour:'2-digit', minute:'2-digit', hour12: false }); }
  catch { return s; }
}

// ── Init ──────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  // Sim modal
  document.getElementById('open-sim-btn').addEventListener('click', openSimModal);
  document.getElementById('sim-close-btn').addEventListener('click', closeSimModal);
  document.getElementById('sim-run-btn').addEventListener('click', runSimulation);
  document.getElementById('sim-modal').addEventListener('click', e => {
    if (e.target === e.currentTarget) closeSimModal();
  });
  // Keyboard close
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeSimModal();
  });
});
