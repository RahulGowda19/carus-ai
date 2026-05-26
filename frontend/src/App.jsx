import React, { useEffect, useRef, useState, useCallback } from 'react';
import { createChart, CandlestickSeries } from 'lightweight-charts';

// ─── Tokens ──────────────────────────────────────────────────────────────────
const UP    = '#22c55e';
const DOWN  = '#ef4444';
const SIDE  = '#94a3b8';
const PRED  = '#a855f7';
const GOLD  = '#f59e0b';
const BLUE  = '#3b82f6';
const BG    = '#0a0f1e';
const CARD  = '#111827';
const BORD  = '#1f2937';

function dCol(d) {
  if (!d) return SIDE;
  const u = d.toUpperCase();
  if (u === 'UP'   || u === 'BULLISH') return UP;
  if (u === 'DOWN' || u === 'BEARISH') return DOWN;
  return SIDE;
}
function dArrow(d) {
  if (!d) return '→';
  const u = d.toUpperCase();
  if (u === 'UP'   || u === 'BULLISH') return '▲';
  if (u === 'DOWN' || u === 'BEARISH') return '▼';
  return '→';
}

// ─── Chart ───────────────────────────────────────────────────────────────────
function CandleChart({ history, forecastCandles }) {
  const ref   = useRef();
  const chart = useRef();
  const hist  = useRef();
  const pred  = useRef();

  useEffect(() => {
    if (!ref.current) return;
    const c = createChart(ref.current, {
      layout: { background: { color: 'transparent' }, textColor: '#6b7280' },
      grid:   { vertLines: { color: '#111827' }, horzLines: { color: '#111827' } },
      width:  ref.current.clientWidth,
      height: 280,
      timeScale: { borderColor: '#1f2937', timeVisible: true, secondsVisible: false },
      rightPriceScale: { borderColor: '#1f2937' },
      crosshair: { mode: 1 },
    });
    hist.current = c.addSeries(CandlestickSeries, {
      upColor: UP, downColor: DOWN, borderVisible: false,
      wickUpColor: UP, wickDownColor: DOWN,
    });
    pred.current = c.addSeries(CandlestickSeries, {
      upColor: PRED, downColor: PRED, borderVisible: false,
      wickUpColor: PRED, wickDownColor: PRED,
      lastValueVisible: false, priceLineVisible: false,
    });
    chart.current = c;
    const resize = () => { if (ref.current) c.applyOptions({ width: ref.current.clientWidth }); };
    window.addEventListener('resize', resize);
    return () => { window.removeEventListener('resize', resize); c.remove(); };
  }, []);

  useEffect(() => {
    if (!hist.current || !history?.length) return;
    hist.current.setData(history);
    chart.current?.timeScale().fitContent();
  }, [history]);

  useEffect(() => {
    if (!pred.current || !forecastCandles?.length) return;
    pred.current.setData(forecastCandles);
  }, [forecastCandles]);

  return <div ref={ref} style={{ width: '100%' }} />;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────
function Badge({ label, color, bg }) {
  return (
    <span style={{
      display: 'inline-block', padding: '0.15rem 0.55rem',
      borderRadius: 99, fontSize: '0.65rem', fontWeight: 700,
      background: bg || `${color}22`, color, border: `1px solid ${color}44`,
      letterSpacing: '0.05em', textTransform: 'uppercase',
    }}>{label}</span>
  );
}

function Divider() {
  return <div style={{ height: 1, background: BORD, margin: '0.75rem 0' }} />;
}

function SectionTitle({ children }) {
  return (
    <div style={{
      fontSize: '0.65rem', fontWeight: 700, letterSpacing: '0.12em',
      textTransform: 'uppercase', color: '#4b5563', marginBottom: '0.75rem',
    }}>{children}</div>
  );
}

// ─── App ─────────────────────────────────────────────────────────────────────
export default function App() {
  const [data,   setData]   = useState(null);
  const [tf,     setTf]     = useState('1h');
  const [tfs,    setTfs]    = useState(['5m','15m','30m','1h']);
  const [age,    setAge]    = useState(0);
  const [tab,    setTab]    = useState('chart');   // chart | signals | analysis | news
  const timerRef = useRef();

  const fetchState = useCallback(async () => {
    try {
      const json = await fetch('/api/state').then(r => r.json());
      setData(json);
      setAge(0);
    } catch (e) { console.error(e); }
  }, []);

  const switchTf = useCallback(async (t) => {
    setTf(t);
    await fetch(`/api/tf/${t}`, { method: 'POST' });
    setTimeout(fetchState, 3000);
  }, [fetchState]);

  useEffect(() => {
    fetchState();
    const poll = setInterval(fetchState, 60000);
    return () => clearInterval(poll);
  }, [fetchState]);

  useEffect(() => {
    timerRef.current = setInterval(() => setAge(a => a + 1), 1000);
    return () => clearInterval(timerRef.current);
  }, []);

  useEffect(() => {
    fetch('/api/timeframes')
      .then(r => r.json())
      .then(j => { if (j.timeframes) setTfs(j.timeframes); if (j.current) setTf(j.current); })
      .catch(() => {});
  }, []);

  const ens  = data?.ensemble   || {};
  const sigs = data?.signals    || {};
  const ind  = data?.indicators || {};
  const fc   = data?.forecast   || [];
  const news = data?.news       || [];
  const llm  = data?.llm_details || {};
  const price = data?.price;
  const dirCol   = dCol(ens.direction);
  const dirArrow = dArrow(ens.direction);

  const BASE = { minHeight: '100vh', background: BG, color: '#f9fafb',
                 fontFamily: "'Inter',system-ui,sans-serif", paddingBottom: 80 };

  // ── Sticky header ──────────────────────────────────────────────────────────
  const Header = (
    <div style={{
      position: 'sticky', top: 0, zIndex: 50,
      background: `${BG}f0`, backdropFilter: 'blur(16px)',
      borderBottom: `1px solid ${BORD}`,
      padding: '0.75rem 1rem',
    }}>
      {/* Row 1 – brand + price */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <span style={{ fontSize: '1.1rem', fontWeight: 900, letterSpacing: '-0.03em' }}>
            <span style={{ color: BLUE }}>CARUS</span>
            <span style={{ color: '#f9fafb' }}>.AI</span>
          </span>
          <span style={{ marginLeft: '0.5rem', fontSize: '0.65rem', color: '#374151',
                         fontWeight: 600, letterSpacing: '0.05em' }}>XAUUSD</span>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontSize: '1.35rem', fontWeight: 800, letterSpacing: '-0.02em', lineHeight: 1 }}>
            {price ? `$${price.toLocaleString(undefined, { minimumFractionDigits: 1 })}` : '—'}
          </div>
          <div style={{ fontSize: '0.6rem', color: age < 5 ? UP : '#4b5563', marginTop: 2 }}>
            {age < 5 ? '● live' : `${age}s ago`}
          </div>
        </div>
      </div>

      {/* Row 2 – TF + ensemble direction badge */}
      <div style={{ display: 'flex', justifyContent: 'space-between',
                    alignItems: 'center', marginTop: '0.6rem' }}>
        <div style={{ display: 'flex', gap: '0.4rem' }}>
          {tfs.map(t => (
            <button key={t} onClick={() => switchTf(t)} style={{
              padding: '0.3rem 0.7rem', borderRadius: 99, fontSize: '0.72rem',
              fontWeight: 700, cursor: 'pointer', border: 'none',
              background: tf === t ? BLUE : '#1f2937',
              color: tf === t ? '#fff' : '#6b7280',
              transition: 'all 0.15s',
            }}>{t}</button>
          ))}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <span style={{ fontSize: '1.1rem', color: dirCol }}>{dirArrow}</span>
          <span style={{ fontSize: '0.85rem', fontWeight: 800, color: dirCol }}>
            {ens.direction || '—'}
          </span>
          {ens.confidence > 0 && (
            <Badge label={`${ens.confidence}%`} color={dirCol} />
          )}
        </div>
      </div>
    </div>
  );

  // ── Bottom nav ─────────────────────────────────────────────────────────────
  const NAV_TABS = [
    { id: 'chart',    icon: '📈', label: 'Chart'    },
    { id: 'signals',  icon: '⚡', label: 'Signals'  },
    { id: 'analysis', icon: '🧠', label: 'AI Panel' },
    { id: 'news',     icon: '📰', label: 'News'     },
  ];
  const BottomNav = (
    <div style={{
      position: 'fixed', bottom: 0, left: 0, right: 0, zIndex: 50,
      background: `${CARD}f8`, backdropFilter: 'blur(16px)',
      borderTop: `1px solid ${BORD}`,
      display: 'grid', gridTemplateColumns: 'repeat(4,1fr)',
    }}>
      {NAV_TABS.map(t => (
        <button key={t.id} onClick={() => setTab(t.id)} style={{
          background: 'none', border: 'none', padding: '0.75rem 0.25rem',
          cursor: 'pointer', display: 'flex', flexDirection: 'column',
          alignItems: 'center', gap: 3,
          color: tab === t.id ? BLUE : '#4b5563',
          borderTop: `2px solid ${tab === t.id ? BLUE : 'transparent'}`,
          transition: 'all 0.15s',
        }}>
          <span style={{ fontSize: '1.1rem' }}>{t.icon}</span>
          <span style={{ fontSize: '0.6rem', fontWeight: 700, letterSpacing: '0.04em' }}>
            {t.label}
          </span>
        </button>
      ))}
    </div>
  );

  const P = '1rem'; // page padding

  // ── CHART TAB ─────────────────────────────────────────────────────────────
  const ChartTab = (
    <div>
      {/* Ensemble hero */}
      <div style={{
        margin: P, borderRadius: '1rem',
        background: `linear-gradient(135deg,${dirCol}18,${dirCol}08)`,
        border: `1px solid ${dirCol}33`,
        padding: '1.25rem',
      }}>
        <div style={{ fontSize: '0.65rem', fontWeight: 700, color: dirCol,
                      letterSpacing: '0.1em', textTransform: 'uppercase', marginBottom: '0.5rem' }}>
          Ensemble Signal
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <span style={{ fontSize: '2.5rem', lineHeight: 1 }}>{dirArrow}</span>
          <div>
            <div style={{ fontSize: '1.6rem', fontWeight: 900, color: dirCol, lineHeight: 1 }}>
              {ens.direction || '—'}
            </div>
            <div style={{ fontSize: '0.8rem', color: '#9ca3af', marginTop: 3 }}>
              {ens.confidence > 0 ? `${ens.confidence}% confidence` : ''}
              {ens.edge !== undefined && ens.edge !== 0
                ? `  ·  edge ${ens.edge > 0 ? '+' : ''}${ens.edge}pts` : ''}
            </div>
          </div>
        </div>
        {ens.rationale && (
          <div style={{ marginTop: '0.75rem', fontSize: '0.75rem', color: '#6b7280',
                        lineHeight: 1.6, borderTop: `1px solid ${BORD}`, paddingTop: '0.6rem' }}>
            {ens.rationale}
          </div>
        )}
      </div>

      {/* Chart card */}
      <div style={{ margin: `0 ${P}`, borderRadius: '1rem',
                    background: CARD, border: `1px solid ${BORD}`, overflow: 'hidden' }}>
        <div style={{ padding: '0.75rem 1rem 0',
                      display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontSize: '0.75rem', fontWeight: 700, color: '#9ca3af' }}>Price Chart</span>
          <span style={{ fontSize: '0.62rem', color: '#374151' }}>
            <span style={{ color: UP }}>▬</span> history &nbsp;
            <span style={{ color: PRED }}>▬</span> forecast
          </span>
        </div>
        <CandleChart history={data?.chart} forecastCandles={data?.forecast_candles} />
      </div>

      {/* Forecast scroll */}
      <div style={{ margin: `${P} 0 0`, padding: `0 ${P}` }}>
        <SectionTitle>10-Bar Forecast</SectionTitle>
        <div style={{ display: 'flex', gap: '0.6rem', overflowX: 'auto',
                      paddingBottom: '0.5rem', scrollbarWidth: 'none' }}>
          {fc.map(p => {
            const c = p.pred === 'UP' ? UP : DOWN;
            return (
              <div key={p.step} style={{
                flexShrink: 0, width: 110,
                background: CARD, border: `1px solid ${c}33`,
                borderRadius: '0.75rem', padding: '0.75rem',
                opacity: p.step > 5 ? 0.6 : 1,
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between',
                              fontSize: '0.6rem', color: '#4b5563', marginBottom: 6 }}>
                  <span style={{ fontWeight: 700 }}>H+{p.step}</span>
                  <span>{p.time}</span>
                </div>
                <div style={{ color: c, fontWeight: 800, fontSize: '0.9rem', marginBottom: 4 }}>
                  {p.pred === 'UP' ? '▲' : '▼'} {p.pred}
                </div>
                <div style={{ fontSize: '0.72rem', color: '#d1d5db', fontWeight: 600 }}>
                  ${p.c?.toLocaleString(undefined, { minimumFractionDigits: 1 })}
                </div>
                <div style={{ fontSize: '0.62rem', color: '#4b5563', marginTop: 2 }}>
                  {p.conf}% conf
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );

  // ── SIGNALS TAB ───────────────────────────────────────────────────────────
  const SIGNAL_ROWS = [
    { label: 'CNN-LSTM',    sig: sigs.cnn,
      detail: `${sigs.cnn_conf?.toFixed(0) ?? '—'}% conf`, weight: '50%', dot: true },
    { label: 'Order Flow',  sig: sigs.orderflow,
      detail: 'market structure',                           weight: '18%', dot: false },
    { label: 'gemma2:2b',   sig: sigs.fast_llm,
      detail: 'fast · 90s',                                weight: '10%',
      dot: sigs.ollama_ok, dotCol: sigs.ollama_ok ? UP : DOWN },
    { label: 'qwen3.5:4b',  sig: sigs.qwen_llm,
      detail: 'mid · 120s',                                weight: '10%', dot: false },
    { label: 'gemma4:e4b',  sig: sigs.deep_llm,
      detail: 'deep · 15m',                                weight: '7%',  dot: false },
    { label: 'deepseek-r1', sig: sigs.reason_llm,
      detail: `reason · 20m · ${sigs.reason_conv ?? '—'}`, weight: '5%', dot: false },
  ];

  const SignalsTab = (
    <div style={{ padding: P }}>
      <SectionTitle>Signal Breakdown</SectionTitle>
      <div style={{ borderRadius: '1rem', background: CARD,
                    border: `1px solid ${BORD}`, overflow: 'hidden' }}>
        {SIGNAL_ROWS.map((r, i) => {
          const c = dCol(r.sig);
          return (
            <div key={i} style={{
              display: 'flex', alignItems: 'center',
              padding: '0.85rem 1rem',
              borderBottom: i < SIGNAL_ROWS.length - 1 ? `1px solid ${BORD}` : 'none',
            }}>
              {/* Weight bar */}
              <div style={{
                width: 3, height: 36, borderRadius: 99,
                background: c, marginRight: '0.85rem', flexShrink: 0,
              }} />
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <span style={{ fontSize: '0.8rem', fontWeight: 700, color: '#e5e7eb' }}>
                    {r.label}
                  </span>
                  {r.dot !== undefined && (
                    <span style={{ fontSize: '0.55rem',
                                   color: r.dotCol || (r.dot ? UP : '#374151') }}>●</span>
                  )}
                </div>
                <div style={{ fontSize: '0.65rem', color: '#6b7280', marginTop: 1 }}>{r.detail}</div>
              </div>
              <div style={{ textAlign: 'right', flexShrink: 0 }}>
                <div style={{ fontSize: '0.85rem', fontWeight: 800, color: c }}>
                  {r.sig?.toUpperCase() || '—'}
                </div>
                <div style={{ fontSize: '0.6rem', color: '#374151', marginTop: 1 }}>{r.weight}</div>
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ marginTop: P }}>
        <SectionTitle>Technical Indicators</SectionTitle>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: '0.6rem' }}>
          {[
            { label: 'RSI',         val: ind.rsi?.toFixed(1),
              sub: ind.rsi > 70 ? 'Overbought' : ind.rsi < 30 ? 'Oversold' : 'Neutral',
              col: ind.rsi > 70 ? DOWN : ind.rsi < 30 ? UP : SIDE },
            { label: 'ADX',         val: ind.adx?.toFixed(1),
              sub: ind.adx > 25 ? 'Trending' : 'Ranging',
              col: ind.adx > 25 ? GOLD : SIDE },
            { label: 'ATR%',        val: ind.atr_pct?.toFixed(3),
              sub: 'Volatility', col: SIDE },
            { label: 'Resistance',  val: `+${ind.dist_resistance?.toFixed(2)}%`,
              sub: 'to res', col: DOWN },
            { label: 'Support',     val: `-${ind.dist_support?.toFixed(2)}%`,
              sub: 'to sup', col: UP },
            { label: 'Ollama',      val: sigs.ollama_ok ? 'Online' : 'Offline',
              sub: '4 LLM models', col: sigs.ollama_ok ? UP : DOWN },
          ].map((item, i) => (
            <div key={i} style={{
              background: CARD, border: `1px solid ${BORD}`,
              borderRadius: '0.75rem', padding: '0.75rem',
            }}>
              <div style={{ fontSize: '0.6rem', color: '#6b7280',
                            fontWeight: 600, textTransform: 'uppercase',
                            letterSpacing: '0.06em', marginBottom: 4 }}>
                {item.label}
              </div>
              <div style={{ fontSize: '1rem', fontWeight: 800, color: item.col }}>
                {item.val ?? '—'}
              </div>
              <div style={{ fontSize: '0.6rem', color: '#4b5563', marginTop: 2 }}>{item.sub}</div>
            </div>
          ))}
        </div>
      </div>

      <div style={{ marginTop: P }}>
        <SectionTitle>Order Flow</SectionTitle>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2,1fr)', gap: '0.6rem' }}>
          {[
            { label: 'Bull Order Block', active: ind.in_bull_ob, col: UP },
            { label: 'Bear Order Block', active: ind.in_bear_ob, col: DOWN },
            { label: 'Bull FVG',         active: ind.bull_fvg,   col: UP },
            { label: 'Bear FVG',         active: ind.bear_fvg,   col: DOWN },
          ].map((item, i) => (
            <div key={i} style={{
              background: item.active ? `${item.col}18` : CARD,
              border: `1px solid ${item.active ? item.col + '55' : BORD}`,
              borderRadius: '0.75rem', padding: '0.75rem',
              display: 'flex', alignItems: 'center', gap: '0.6rem',
            }}>
              <span style={{ fontSize: '1rem' }}>{item.active ? '●' : '○'}</span>
              <div>
                <div style={{ fontSize: '0.72rem', fontWeight: 700,
                              color: item.active ? item.col : '#6b7280' }}>
                  {item.active ? 'ACTIVE' : 'none'}
                </div>
                <div style={{ fontSize: '0.6rem', color: '#4b5563' }}>{item.label}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );

  // ── ANALYSIS TAB ──────────────────────────────────────────────────────────
  const LLM_MODELS = [
    { key: 'fast',   name: 'gemma2:2b',   role: 'Fast Read',       sigKey: 'sentiment' },
    { key: 'qwen',   name: 'qwen3.5:4b',  role: 'Cross-Check',     sigKey: 'sentiment' },
    { key: 'deep',   name: 'gemma4:e4b',  role: 'Deep Analysis',   sigKey: 'direction' },
    { key: 'reason', name: 'deepseek-r1', role: 'Final Verdict',   sigKey: 'direction' },
  ];

  const AnalysisTab = (
    <div style={{ padding: P }}>
      <SectionTitle>LLM Deliberation Chain</SectionTitle>
      {/* Chain connector */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem',
                    marginBottom: '1rem', overflowX: 'auto', paddingBottom: 4 }}>
        {LLM_MODELS.map((m, i) => {
          const md      = llm[m.key] || {};
          const hasData = !!md.timestamp;
          const sig     = hasData ? md[m.sigKey] : null;
          const c       = hasData ? dCol(sig) : '#374151';
          return (
            <React.Fragment key={m.key}>
              <div style={{ flexShrink: 0, textAlign: 'center' }}>
                <div style={{
                  width: 40, height: 40, borderRadius: '50%',
                  background: hasData ? `${c}22` : '#111827',
                  border: `2px solid ${hasData ? c + '55' : '#1f2937'}`,
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  fontSize: hasData ? '0.9rem' : '0.7rem', margin: '0 auto',
                  color: hasData ? c : '#374151',
                }}>
                  {hasData ? dArrow(sig) : '…'}
                </div>
                <div style={{ fontSize: '0.55rem', color: hasData ? '#6b7280' : '#374151',
                              marginTop: 3, whiteSpace: 'nowrap' }}>
                  {m.name.split(':')[0]}
                </div>
              </div>
              {i < LLM_MODELS.length - 1 && (
                <div style={{ flex: 1, height: 2,
                              background: hasData ? `${c}33` : BORD,
                              minWidth: 16, flexShrink: 0 }} />
              )}
            </React.Fragment>
          );
        })}
      </div>

      {/* Model cards */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
        {LLM_MODELS.map(({ key, name, role, sigKey }) => {
          const m        = llm[key] || {};
          const hasData  = !!m.timestamp;
          const sig      = hasData ? m[sigKey] : null;
          const c        = hasData ? dCol(sig) : '#374151';
          const ts       = hasData
            ? new Date(m.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
            : null;

          // Filter out em-dash placeholder strings
          const real = v => v && v !== '—' && v !== '–' ? v : null;
          const catalyst = real(m.key_driver) || real(m.catalyst)
                        || real(m.primary_catalyst) || real(m.key_reason);
          const reasoning = real(m.reasoning);

          // Expected cycle labels for pending state
          const cycles = { fast: '~90 s', qwen: '~2 min', deep: '~15 min', reason: '~20 min' };

          return (
            <div key={key} style={{
              background: CARD, borderRadius: '1rem',
              border: `1px solid ${hasData ? BORD : '#1a2030'}`,
              borderLeft: `3px solid ${hasData ? c : '#1f2937'}`,
              padding: '1rem',
              opacity: hasData ? 1 : 0.65,
            }}>
              {/* Header row */}
              <div style={{ display: 'flex', justifyContent: 'space-between',
                            alignItems: 'flex-start', marginBottom: hasData ? '0.5rem' : 0 }}>
                <div>
                  <div style={{ fontSize: '0.8rem', fontWeight: 800,
                                color: hasData ? '#e5e7eb' : '#4b5563' }}>{name}</div>
                  <div style={{ fontSize: '0.6rem', color: '#374151', marginTop: 1 }}>{role}</div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  {hasData ? (
                    <>
                      <div style={{ fontSize: '0.9rem', fontWeight: 800, color: c }}>
                        {sig?.toUpperCase() || '—'}
                      </div>
                      {m.confidence > 0 && (
                        <div style={{ fontSize: '0.6rem', color: '#6b7280' }}>
                          {(m.confidence * 100).toFixed(0)}% conf
                        </div>
                      )}
                    </>
                  ) : (
                    <div style={{ fontSize: '0.7rem', color: '#374151' }}>
                      ⏳ {cycles[key]}
                    </div>
                  )}
                </div>
              </div>

              {/* Pending state */}
              {!hasData && (
                <div style={{ marginTop: '0.5rem', fontSize: '0.7rem', color: '#374151',
                              fontStyle: 'italic' }}>
                  Waiting for first analysis… ({cycles[key]} cycle)
                </div>
              )}

              {/* Catalyst */}
              {hasData && catalyst && (
                <div style={{
                  fontSize: '0.72rem', color: BLUE, fontWeight: 600,
                  marginBottom: '0.4rem', lineHeight: 1.4,
                }}>
                  {catalyst}
                </div>
              )}

              {/* Reasoning */}
              {hasData && reasoning && (
                <div style={{ fontSize: '0.72rem', color: '#9ca3af', lineHeight: 1.6 }}>
                  {reasoning.length > 180 ? reasoning.slice(0, 180) + '…' : reasoning}
                </div>
              )}

              {/* Agreement / deliberation details */}
              {m.agrees_with_fast !== undefined && (
                <div style={{
                  marginTop: '0.5rem', fontSize: '0.65rem',
                  padding: '0.35rem 0.6rem', borderRadius: '0.4rem',
                  background: m.agrees_with_fast ? `${UP}15` : `${GOLD}15`,
                  color: m.agrees_with_fast ? UP : GOLD,
                  fontWeight: 600,
                }}>
                  {m.agrees_with_fast ? '✓ Agrees with gemma2' : '⚡ Challenges gemma2'}
                  {m.disagreement_reason
                    ? `: ${m.disagreement_reason.slice(0, 80)}`
                    : ''}
                </div>
              )}
              {m.panel_consensus && (
                <div style={{ marginTop: '0.35rem', fontSize: '0.62rem', color: '#4b5563' }}>
                  Panel consensus: <strong style={{ color: '#9ca3af' }}>{m.panel_consensus}</strong>
                </div>
              )}
              {(m.strongest_bull_arg || m.strongest_bear_arg) && (
                <div style={{ marginTop: '0.5rem', display: 'flex', flexDirection: 'column', gap: 4 }}>
                  {m.strongest_bull_arg && (
                    <div style={{ fontSize: '0.65rem' }}>
                      <span style={{ color: UP, fontWeight: 700 }}>Bull: </span>
                      <span style={{ color: '#6b7280' }}>{m.strongest_bull_arg.slice(0, 90)}</span>
                    </div>
                  )}
                  {m.strongest_bear_arg && (
                    <div style={{ fontSize: '0.65rem' }}>
                      <span style={{ color: DOWN, fontWeight: 700 }}>Bear: </span>
                      <span style={{ color: '#6b7280' }}>{m.strongest_bear_arg.slice(0, 90)}</span>
                    </div>
                  )}
                </div>
              )}
              {ts && (
                <div style={{ marginTop: '0.4rem', fontSize: '0.58rem', color: '#1f2937' }}>
                  Updated {ts}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Self-trainer */}
      <div style={{ marginTop: P, padding: '0.85rem 1rem',
                    background: CARD, borderRadius: '0.75rem',
                    border: `1px solid ${BORD}` }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <div style={{ fontSize: '0.72rem', fontWeight: 700, color: '#9ca3af' }}>
              Self-Trainer Accuracy
            </div>
            <div style={{ fontSize: '0.62rem', color: '#4b5563', marginTop: 1 }}>
              last 50 predictions
            </div>
          </div>
          <div style={{ fontSize: '1.2rem', fontWeight: 900,
                        color: data?.accuracy !== 'n/a' ? GOLD : '#374151' }}>
            {data?.accuracy ?? 'n/a'}
          </div>
        </div>
        <Divider />
        <div style={{ fontSize: '0.65rem', color: '#4b5563' }}>
          TF: <span style={{ color: BLUE }}>{data?.tf ?? tf}</span>
          &nbsp;·&nbsp; Bar closes ~{data?.bar_closes_min ?? '—'} min
          &nbsp;·&nbsp; Auto-retrain after 40 new outcomes
        </div>
      </div>
    </div>
  );

  // ── NEWS TAB ──────────────────────────────────────────────────────────────
  const NewsTab = (
    <div style={{ padding: P }}>
      <SectionTitle>Live News Feed (RSS)</SectionTitle>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
        {news.length === 0
          ? (
            <div style={{ textAlign: 'center', padding: '2rem', color: '#374151' }}>
              <div style={{ fontSize: '1.5rem', marginBottom: '0.5rem' }}>📡</div>
              <div style={{ fontSize: '0.8rem' }}>Fetching headlines…</div>
            </div>
          )
          : news.map((n, i) => (
            <div key={i} style={{
              background: CARD, borderRadius: '0.75rem',
              border: `1px solid ${BORD}`, padding: '0.85rem 1rem',
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: 5 }}>
                <Badge label={n.source} color={BLUE} />
                <span style={{ fontSize: '0.62rem', color: '#374151' }}>{n.time}</span>
              </div>
              <div style={{ fontSize: '0.8rem', color: '#e5e7eb', lineHeight: 1.5 }}>{n.title}</div>
            </div>
          ))
        }
      </div>

      {/* LLM news summaries */}
      {(llm.fast?.timestamp) && (
        <div style={{ marginTop: P }}>
          <SectionTitle>LLM News Interpretation</SectionTitle>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
            {['fast', 'qwen'].map(key => {
              const m   = llm[key];
              if (!m?.timestamp) return null;
              const sig = m.sentiment;
              const c   = dCol(sig);
              const mdl = key === 'fast' ? 'gemma2:2b' : 'qwen3.5:4b';
              return (
                <div key={key} style={{
                  background: CARD, borderRadius: '0.75rem',
                  border: `1px solid ${BORD}`, borderLeft: `3px solid ${c}`,
                  padding: '0.85rem 1rem',
                }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between',
                                marginBottom: '0.4rem' }}>
                    <span style={{ fontSize: '0.72rem', fontWeight: 700, color: '#9ca3af' }}>{mdl}</span>
                    <span style={{ fontSize: '0.8rem', fontWeight: 800, color: c }}>
                      {sig?.toUpperCase() || '—'}
                      {m.confidence ? ` · ${(m.confidence * 100).toFixed(0)}%` : ''}
                    </span>
                  </div>
                  {(m.key_driver && m.key_driver !== '—') || (m.catalyst && m.catalyst !== '—') ? (
                    <div style={{ fontSize: '0.68rem', color: BLUE, marginBottom: 4 }}>
                      {m.key_driver !== '—' ? m.key_driver : m.catalyst}
                    </div>
                  ) : null}
                  {m.reasoning && (
                    <div style={{ fontSize: '0.7rem', color: '#6b7280', lineHeight: 1.6 }}>
                      {m.reasoning}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div style={{ marginTop: P, textAlign: 'center', fontSize: '0.6rem', color: '#1f2937' }}>
        HONEST CEILING ~46-52% directional accuracy. Not financial advice.
      </div>
    </div>
  );

  return (
    <div style={BASE}>
      {Header}
      {tab === 'chart'    && ChartTab}
      {tab === 'signals'  && SignalsTab}
      {tab === 'analysis' && AnalysisTab}
      {tab === 'news'     && NewsTab}
      {BottomNav}
    </div>
  );
}
