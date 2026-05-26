"""
LLM sentiment pipeline — deliberation chain design.

Models run on staggered cycles and each one sees the previous model's
conclusion, creating a genuine discussion rather than isolated opinions:

  FAST   gemma2:2b    (90s)  — first read on raw news
  QWEN   qwen3.5:4b  (120s)  — sees fast's view, agrees / challenges
  DEEP   gemma4:e4b  (15min) — sees fast + qwen panel, adds macro depth
  REASON deepseek-r1 (20min) — sees all three, final deliberated verdict

Each model is explicitly prompted to engage with prior views, not ignore them.
"""

import json
import logging
import threading
import time
import re
import requests
from collections import deque
from datetime import datetime, timezone

log = logging.getLogger(__name__)

OLLAMA_BASE  = "http://localhost:11434"
FAST_MODEL   = "gemma2:2b"
QWEN_MODEL   = "qwen3.5:4b"
DEEP_MODEL   = "gemma4:e4b"
REASON_MODEL = "deepseek-r1:7b"

# ---------------------------------------------------------------------------
# Ollama REST call
# ---------------------------------------------------------------------------

def _ollama_generate(model: str, prompt: str, timeout: int = 60,
                     think: bool = True) -> str:
    """
    Stream the response so `timeout` = max silence between tokens,
    not total wall-clock time.  This prevents false timeouts when
    models need to reload from disk (cold-start) before the first token.
    connect_timeout=30s  read_timeout=`timeout`s per chunk.
    """
    payload = {"model": model, "prompt": prompt, "stream": True}
    if not think:
        # Qwen3 family: disable built-in chain-of-thought.
        # `think` field is Qwen3-only — never send to other models (400 error).
        payload["think"] = False
        payload["prompt"] = "/no_think\n" + prompt
    try:
        with requests.post(
            f"{OLLAMA_BASE}/api/generate",
            json=payload,
            stream=True,
            timeout=(30, timeout),   # (connect_timeout, read_timeout per chunk)
        ) as r:
            r.raise_for_status()
            parts = []
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                parts.append(chunk.get("response", ""))
                if chunk.get("done"):
                    break
            return "".join(parts)
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Ollama not running — start with: ollama serve")
    except Exception as e:
        raise RuntimeError(f"Ollama error: {e}")


def _parse_json_response(text: str) -> dict:
    """Extract first JSON object, stripping <think>...</think> blocks first."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end   = text.rfind("}") + 1
    if start == -1 or end == 0:
        return {}
    try:
        return json.loads(text[start:end])
    except json.JSONDecodeError:
        return {}


def _fmt_peer(result: dict, label: str) -> str:
    """Format a prior model's result as a readable peer-opinion string."""
    if not result or not result.get("timestamp"):
        return f"  {label}: not yet available"
    direction = (result.get("sentiment") or result.get("direction") or "?").upper()
    conf      = result.get("confidence", 0.5)
    reasoning = result.get("reasoning", "—")
    catalyst  = result.get("key_driver") or result.get("catalyst") or result.get("key_reason") or "—"
    return (f"  {label}: {direction}  conf={conf:.0%}\n"
            f"    reason: {reasoning}\n"
            f"    catalyst: {catalyst}")


# ---------------------------------------------------------------------------
# Tier 1 — Fast (gemma2:2b)  every 90s
# First read — raw headlines, no prior context
# ---------------------------------------------------------------------------

_FAST_PROMPT = """You are a gold futures (XAUUSD) trading signal assistant.
Analyze these recent news headlines and output ONLY valid JSON.

Headlines:
{headlines}

Recent model performance (self-correction):
{performance}

Output exactly this JSON — no other text:
{{"sentiment": "bullish"|"bearish"|"neutral", "confidence": 0.0-1.0, "urgency": "high"|"medium"|"low", "key_driver": "one short phrase", "reasoning": "max 2 sentences"}}

Rules:
- bullish = news likely pushes gold price UP in next 1-4h
- bearish = news likely pushes gold price DOWN in next 1-4h
- neutral = no clear directional impact
- confidence 0.5 = genuinely uncertain, 0.8+ = strong signal
"""

def fast_sentiment(headlines: str, performance_ctx: str = "No recent data.") -> dict:
    prompt = _FAST_PROMPT.format(headlines=headlines[:2000], performance=performance_ctx)
    raw    = _ollama_generate(FAST_MODEL, prompt, timeout=25)
    result = _parse_json_response(raw)
    result["model"]     = FAST_MODEL
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    return result


# ---------------------------------------------------------------------------
# Tier 2 — Qwen mid-tier (qwen3.5:4b)  every 120s
# Sees fast's view — must explicitly agree or challenge it
# ---------------------------------------------------------------------------

_QWEN_PROMPT = """You are a quantitative analyst specializing in XAUUSD (gold futures).

Market snapshot:
  Price: ${price}  RSI: {rsi}  ADX: {adx}  ATR: {atr_pct:.2f}%

Headlines:
{headlines}

--- Peer opinion (gemma2:2b, fast read) ---
{fast_view}
---

Your task:
1. Review the fast model's view above.
2. Independently assess the same headlines + market data.
3. State whether you agree, partially agree, or disagree — and why.

Output ONLY valid JSON — no markdown, no explanation outside the JSON:
{{"sentiment": "bullish"|"bearish"|"neutral", "confidence": 0.0-1.0,
  "agrees_with_fast": true|false,
  "disagreement_reason": "why you differ, or null if you agree",
  "catalyst": "brief phrase", "timeframe": "1h"|"4h"|"8h",
  "reasoning": "1-2 sentences including your stance on fast model's view"}}
"""

def qwen_sentiment(headlines: str, market_ctx: dict, fast_result: dict = None) -> dict:
    prompt = _QWEN_PROMPT.format(
        headlines=headlines[:2000],
        price=market_ctx.get("price", "?"),
        rsi=market_ctx.get("rsi", "?"),
        adx=market_ctx.get("adx", "?"),
        atr_pct=float(market_ctx.get("atr_pct", 0.005)) * 100,
        fast_view=_fmt_peer(fast_result, "gemma2:2b"),
    )
    raw    = _ollama_generate(QWEN_MODEL, prompt, timeout=120, think=False)
    result = _parse_json_response(raw)
    result["model"]     = QWEN_MODEL
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    return result


# ---------------------------------------------------------------------------
# Tier 3 — Deep (gemma4:e4b)  every 15 min
# Sees the full fast + qwen panel, adds macro / order-flow depth
# ---------------------------------------------------------------------------

_DEEP_PROMPT = """You are an expert gold market analyst specialising in macro economics,
order flow, and real-time news impact.

Current market data:
  Price: ${price}
  RSI: {rsi}  ADX: {adx}  ATR: {atr_pct:.2f}%
  In bull order block: {in_bull_ob}   In bear order block: {in_bear_ob}
  Bull FVG active: {bull_fvg}   Bear FVG active: {bear_fvg}
  Nearest resistance: +{dist_res:.2f}%   Nearest support: -{dist_sup:.2f}%
  CNN-LSTM signal: {cnn_signal} ({cnn_conf:.1f}% confidence)

--- Panel opinions so far ---
{fast_view}

{qwen_view}
---

Recent news headlines:
{headlines}

Prior call outcomes (self-correction):
{correction_ctx}

Your task:
1. Review what the fast and qwen models said. Note whether they agree or conflict.
2. Apply macro + order-flow context that neither smaller model considered.
3. Give your own independent assessment, explicitly noting where you agree or
   diverge from the panel.

Output ONLY valid JSON:
{{
  "direction": "UP"|"DOWN"|"SIDEWAYS",
  "confidence": 0.0-1.0,
  "panel_consensus": "agree"|"split"|"disagree",
  "time_horizon": "15m"|"1h"|"4h",
  "primary_catalyst": "string",
  "order_flow_note": "string",
  "news_impact": "high"|"medium"|"low"|"none",
  "risk_note": "what would invalidate this call",
  "reasoning": "max 3 sentences — include your view on the panel debate"
}}
"""

def deep_analysis(market_ctx: dict, headlines: str, correction_ctx: str = "",
                  fast_result: dict = None, qwen_result: dict = None) -> dict:
    prompt = _DEEP_PROMPT.format(
        headlines=headlines[:3000],
        correction_ctx=correction_ctx or "No prior calls yet.",
        fast_view=_fmt_peer(fast_result, "gemma2:2b (fast)"),
        qwen_view=_fmt_peer(qwen_result, "qwen3.5:4b (mid)"),
        **market_ctx,
    )
    raw    = _ollama_generate(DEEP_MODEL, prompt, timeout=180)
    result = _parse_json_response(raw)
    result["model"]     = DEEP_MODEL
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    return result


# ---------------------------------------------------------------------------
# Tier 4 — Reason (deepseek-r1:7b)  every 20 min
# Sees the full three-model debate, delivers the deliberated final verdict
# ---------------------------------------------------------------------------

_REASON_PROMPT = """You are a systematic trading analyst for XAUUSD gold futures.
You are the final decision-maker in a four-model deliberation panel.

Market data:
  Price: ${price}  RSI: {rsi}  ADX: {adx}  ATR: {atr_pct:.2f}%
  Order blocks: bull={in_bull_ob}, bear={in_bear_ob}
  FVGs: bull={bull_fvg}, bear={bear_fvg}
  Key levels: resistance +{dist_res:.2f}%, support -{dist_sup:.2f}%
  CNN signal: {cnn_signal} ({cnn_conf:.1f}%)

--- Full panel debate ---
{fast_view}

{qwen_view}

{deep_view}
---

Recent headlines:
{headlines}

Prior outcomes (self-correction):
{correction_ctx}

Your task:
1. Think through the full panel debate above. Where do models agree? Where do they conflict?
2. Weigh each model's argument on its merits, not just by majority vote.
3. Identify the single strongest piece of evidence for and against the majority view.
4. Give your deliberated final verdict.

After reasoning, output ONLY this JSON on its own line:
{{"direction": "UP"|"DOWN"|"SIDEWAYS", "confidence": 0.0-1.0,
  "conviction": "high"|"medium"|"low",
  "panel_agreement": "consensus"|"split"|"conflict",
  "strongest_bull_arg": "one sentence",
  "strongest_bear_arg": "one sentence",
  "key_reason": "your final verdict in one sentence",
  "invalidation": "what would change your view",
  "reasoning": "2-3 sentences summarising the deliberation"}}
"""

def reason_analysis(market_ctx: dict, headlines: str, correction_ctx: str = "",
                    fast_result: dict = None, qwen_result: dict = None,
                    deep_result: dict = None) -> dict:
    prompt = _REASON_PROMPT.format(
        headlines=headlines[:3000],
        correction_ctx=correction_ctx or "No prior calls yet.",
        fast_view=_fmt_peer(fast_result,  "gemma2:2b (fast)"),
        qwen_view=_fmt_peer(qwen_result,  "qwen3.5:4b (mid)"),
        deep_view=_fmt_peer(deep_result,  "gemma4:e4b (deep)"),
        **market_ctx,
    )
    raw    = _ollama_generate(REASON_MODEL, prompt, timeout=240)
    result = _parse_json_response(raw)
    result["model"]     = REASON_MODEL
    result["timestamp"] = datetime.now(timezone.utc).isoformat()
    return result


# ---------------------------------------------------------------------------
# Sentiment manager — async threads, deliberation chain wiring
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Pre-warm — load all models into Ollama memory before the loops start
# ---------------------------------------------------------------------------

def warmup_models():
    """Send a trivial prompt to each model so Ollama loads them into memory."""
    for name, model, timeout, think in [
        ("fast",   FAST_MODEL,   60,  True),
        ("qwen",   QWEN_MODEL,  120,  False),   # /no_think — but may need time to load
        ("deep",   DEEP_MODEL,  180,  True),
        ("reason", REASON_MODEL, 240, True),
    ]:
        try:
            _ollama_generate(model, "Hi", timeout=timeout, think=think)
            log.info("Warmed up %s (%s)", name, model)
        except Exception as e:
            log.warning("Warmup failed for %s: %s", model, e)


class SentimentManager:
    def __init__(self, news_feed=None, outcome_delay_s=3600):
        self.news_feed       = news_feed
        self.outcome_delay_s = outcome_delay_s

        self.state = {
            "fast":   {"sentiment": "neutral",  "confidence": 0.5,
                       "urgency": "low", "key_driver": "—", "reasoning": "—",
                       "model": FAST_MODEL, "timestamp": None},
            "qwen":   {"sentiment": "neutral",  "confidence": 0.5,
                       "catalyst": "—", "reasoning": "—",
                       "model": QWEN_MODEL, "timestamp": None},
            "deep":   {"direction": "SIDEWAYS", "confidence": 0.5,
                       "time_horizon": "1h", "primary_catalyst": "—",
                       "news_impact": "none", "reasoning": "—",
                       "model": DEEP_MODEL, "timestamp": None},
            "reason": {"direction": "SIDEWAYS", "confidence": 0.5,
                       "conviction": "low", "key_reason": "—", "reasoning": "—",
                       "model": REASON_MODEL, "timestamp": None},
            "ollama_ok": False,
        }
        self._lock        = threading.Lock()
        self._correction_log: deque = deque(maxlen=20)
        self._running     = False
        self._market_ctx: dict = {}

        self._fast_thread   = threading.Thread(target=self._fast_loop,   daemon=True)
        self._qwen_thread   = threading.Thread(target=self._qwen_loop,   daemon=True)
        self._deep_thread   = threading.Thread(target=self._deep_loop,   daemon=True)
        self._reason_thread = threading.Thread(target=self._reason_loop, daemon=True)

    def start(self):
        self._running = True
        # Warm up all models in background so first-cycle calls don't cold-start
        threading.Thread(target=warmup_models, daemon=True, name="warmup").start()
        self._fast_thread.start()
        self._qwen_thread.start()
        self._deep_thread.start()
        self._reason_thread.start()
        log.info("SentimentManager started — deliberation chain: %s → %s → %s → %s",
                 FAST_MODEL, QWEN_MODEL, DEEP_MODEL, REASON_MODEL)

    def stop(self):
        self._running = False

    def update_market(self, ctx: dict):
        self._market_ctx = ctx

    def _perf_ctx(self) -> str:
        if not self._correction_log:
            return "No prior calls."
        lines = []
        for entry in list(self._correction_log)[-5:]:
            lines.append(
                f"  Called {entry['call']} at ${entry['price_at_call']:.2f} → "
                f"outcome was {entry['outcome']} "
                f"({'correct' if entry['correct'] else 'WRONG'})"
            )
        return "\n".join(lines)

    def record_outcome(self, call: str, price_at_call: float, actual_outcome: str):
        correct = call.lower() in actual_outcome.lower()
        self._correction_log.append({
            "call": call, "price_at_call": price_at_call,
            "outcome": actual_outcome, "correct": correct,
        })

    # --- thread loops -------------------------------------------------------

    def _fast_loop(self):
        while self._running:
            try:
                headlines = (self.news_feed.all_text(8) if self.news_feed
                             else "No news feed available.")
                result = fast_sentiment(headlines, self._perf_ctx())
                with self._lock:
                    self.state["fast"]      = result
                    self.state["ollama_ok"] = True
            except RuntimeError as e:
                log.warning("Fast LLM unavailable: %s", e)
                with self._lock:
                    self.state["ollama_ok"] = False
            except Exception as e:
                log.warning("Fast sentiment error: %s", e)
            time.sleep(90)

    def _qwen_loop(self):
        time.sleep(8)  # let fast fire first so qwen always has something to review
        while self._running:
            try:
                if not self._market_ctx:
                    time.sleep(20)
                    continue
                headlines = (self.news_feed.all_text(8) if self.news_feed
                             else "No news feed available.")
                with self._lock:
                    fast_snap = dict(self.state["fast"])
                result = qwen_sentiment(headlines, self._market_ctx, fast_snap)
                with self._lock:
                    self.state["qwen"]      = result
                    self.state["ollama_ok"] = True
            except RuntimeError as e:
                log.warning("Qwen LLM unavailable: %s", e)
            except Exception as e:
                log.warning("Qwen sentiment error: %s", e)
            time.sleep(120)

    def _deep_loop(self):
        time.sleep(15)  # wait for fast + qwen to have first results
        while self._running:
            try:
                if not self._market_ctx:
                    time.sleep(30)
                    continue
                headlines = (self.news_feed.all_text(12) if self.news_feed
                             else "No news feed available.")
                with self._lock:
                    fast_snap = dict(self.state["fast"])
                    qwen_snap = dict(self.state["qwen"])
                result = deep_analysis(
                    self._market_ctx, headlines, self._perf_ctx(),
                    fast_snap, qwen_snap,
                )
                with self._lock:
                    self.state["deep"]      = result
                    self.state["ollama_ok"] = True
            except RuntimeError as e:
                log.warning("Deep LLM unavailable: %s", e)
            except Exception as e:
                log.warning("Deep analysis error: %s", e)
            time.sleep(900)

    def _reason_loop(self):
        time.sleep(25)  # wait for all three tiers to have initial results
        while self._running:
            try:
                if not self._market_ctx:
                    time.sleep(30)
                    continue
                headlines = (self.news_feed.all_text(15) if self.news_feed
                             else "No news feed available.")
                with self._lock:
                    fast_snap = dict(self.state["fast"])
                    qwen_snap = dict(self.state["qwen"])
                    deep_snap = dict(self.state["deep"])
                result = reason_analysis(
                    self._market_ctx, headlines, self._perf_ctx(),
                    fast_snap, qwen_snap, deep_snap,
                )
                with self._lock:
                    self.state["reason"]    = result
                    self.state["ollama_ok"] = True
            except RuntimeError as e:
                log.warning("Reason LLM unavailable: %s", e)
            except Exception as e:
                log.warning("Reason analysis error: %s", e)
            time.sleep(1200)

    def get(self) -> dict:
        with self._lock:
            return dict(self.state)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing deliberation chain (requires Ollama running)...")
    print("Pre-warming models (loading into memory)...")
    warmup_models()
    print("Warmup done.\n")
    headlines = """
    - Gold surges 1.2% as Fed signals rate cut pause
    - US CPI hotter than expected at 3.4% — dollar strengthens
    - Middle East tensions escalate, safe-haven demand rises
    """
    market = {"price": 3350.0, "rsi": 55, "adx": 18, "atr_pct": 0.005,
              "in_bull_ob": False, "in_bear_ob": False,
              "bull_fvg": False, "bear_fvg": False,
              "dist_res": 0.15, "dist_sup": 0.04,
              "cnn_signal": "UP", "cnn_conf": 55.0,
              "fast_sentiment": "neutral", "fast_conf": 0.5, "fast_driver": "—"}

    print("\n[1] Fast (gemma2:2b)...")
    fast = fast_sentiment(headlines)
    print(json.dumps(fast, indent=2))

    print("\n[2] Qwen (qwen3.5:4b) — seeing fast's view...")
    qwen = qwen_sentiment(headlines, market, fast)
    print(json.dumps(qwen, indent=2))

    print("\n[3] Deep (gemma4:e4b) — seeing fast + qwen panel...")
    deep = deep_analysis(market, headlines, fast_result=fast, qwen_result=qwen)
    print(json.dumps(deep, indent=2))

    print("\n[4] Reason (deepseek-r1:7b) — full deliberation...")
    reason = reason_analysis(market, headlines, fast_result=fast, qwen_result=qwen, deep_result=deep)
    print(json.dumps(reason, indent=2))
