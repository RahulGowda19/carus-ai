"""
Signal ensemble: CNN-LSTM + order flow + 4 LLM tiers.

Weighting:
  CNN-LSTM technical   : 50%  (stationary features, binary classifier)
  Order flow bias      : 18%  (order block / FVG / key levels)
  Fast LLM  gemma2:2b  : 10%  (real-time news — quick, 90s cycle)
  Qwen      qwen3.5:4b : 10%  (mid-tier cross-check, 120s cycle)
  Deep LLM  gemma4:e4b :  7%  (macro context, 15-min cycle)
  Reason    deepseek-r1:  5%  (chain-of-thought, 20-min cycle)

When Ollama is offline all LLM weights go to CNN-LSTM.
Final output: probability vector [P_DOWN, P_UP] + confidence + rationale.
"""

import numpy as np

CLASSES = ["DOWN", "UP"]

W_CNN    = 0.50
W_OF     = 0.18
W_FAST   = 0.10
W_QWEN   = 0.10
W_DEEP   = 0.07
W_REASON = 0.05


def _sentiment_to_probs(sentiment: str, confidence: float) -> np.ndarray:
    """Map directional string + confidence → [P_DOWN, P_UP]."""
    s    = str(sentiment).upper().strip()
    conf = float(np.clip(confidence, 0.0, 1.0))
    if s in ("BULLISH", "UP"):
        p_up = 0.5 + conf * 0.4
    elif s in ("BEARISH", "DOWN"):
        p_up = 0.5 - conf * 0.4
    else:
        p_up = 0.5
    p_up = float(np.clip(p_up, 0.05, 0.95))
    return np.array([1 - p_up, p_up])


def _orderflow_probs(df_feat_row) -> np.ndarray:
    row        = df_feat_row
    up_score   = 0.0
    down_score = 0.0

    up_score   += float(row.get("in_bull_ob", 0)) * 0.4
    down_score += float(row.get("in_bear_ob", 0)) * 0.4
    up_score   += float(row.get("bull_fvg_active", 0)) * 0.2
    down_score += float(row.get("bear_fvg_active", 0)) * 0.2

    dist_sup = float(row.get("dist_support_pct", 0.01) or 0.01)
    dist_res = float(row.get("dist_resistance_pct", 0.01) or 0.01)
    if dist_sup < dist_res:
        up_score   += 0.2 * (1 - dist_sup / (dist_sup + dist_res + 1e-9))
    else:
        down_score += 0.2 * (1 - dist_res / (dist_sup + dist_res + 1e-9))

    total = up_score + down_score
    if total < 0.05:
        return np.array([0.5, 0.5])

    p_up   = float(np.clip(up_score / (total + 1e-9) * 0.5 + 0.25, 0.05, 0.95))
    p_down = float(np.clip(1.0 - p_up, 0.05, 0.95))
    return np.array([p_down, p_up])


def combine(
    cnn_probs: np.ndarray,
    df_feat_row: dict,
    sentiment_state: dict,
) -> dict:
    """
    Blend all signals into a final probability vector.

    Parameters
    ----------
    cnn_probs       : shape (2,) from model.predict — [P_DOWN, P_UP]
    df_feat_row     : dict of latest feature values
    sentiment_state : dict returned by SentimentManager.get()

    Returns
    -------
    dict with keys: probs, direction, confidence, edge, signals, rationale
    """
    cnn      = np.array(cnn_probs, dtype=float)
    of_probs = _orderflow_probs(df_feat_row)

    ollama_ok = sentiment_state.get("ollama_ok", False)
    fast      = sentiment_state.get("fast",   {})
    qwen      = sentiment_state.get("qwen",   {})
    deep      = sentiment_state.get("deep",   {})
    reason    = sentiment_state.get("reason", {})

    if ollama_ok:
        fast_probs   = _sentiment_to_probs(
            fast.get("sentiment", "neutral"), fast.get("confidence", 0.5))
        qwen_probs   = _sentiment_to_probs(
            qwen.get("sentiment", "neutral"), qwen.get("confidence", 0.5))
        deep_probs   = _sentiment_to_probs(
            deep.get("direction", "SIDEWAYS"), deep.get("confidence", 0.5))
        reason_probs = _sentiment_to_probs(
            reason.get("direction", "SIDEWAYS"), reason.get("confidence", 0.5))
        w_cnn, w_of, w_fast, w_qwen, w_deep, w_reason = (
            W_CNN, W_OF, W_FAST, W_QWEN, W_DEEP, W_REASON)
    else:
        w_cnn  = W_CNN + W_FAST + W_QWEN + W_DEEP + W_REASON
        w_of   = W_OF
        w_fast = w_qwen = w_deep = w_reason = 0.0
        fast_probs = qwen_probs = deep_probs = reason_probs = np.array([0.5, 0.5])

    blended = (
        w_cnn    * cnn
        + w_of   * of_probs
        + w_fast * fast_probs
        + w_qwen * qwen_probs
        + w_deep * deep_probs
        + w_reason * reason_probs
    )
    blended  = np.clip(blended, 0.01, 1.0)
    blended /= blended.sum()

    idx       = int(np.argmax(blended))
    direction = CLASSES[idx]
    confidence = float(blended[idx]) * 100.0
    edge       = confidence - 50.0  # binary: baseline is 50%

    of_note = ""
    if df_feat_row.get("in_bull_ob"):
        of_note = "In bull OB. "
    elif df_feat_row.get("in_bear_ob"):
        of_note = "In bear OB. "
    if df_feat_row.get("bull_fvg_active"):
        of_note += "Bull FVG open. "
    elif df_feat_row.get("bear_fvg_active"):
        of_note += "Bear FVG open. "

    news_note = (
        f"News:{fast.get('sentiment','?')}/"
        f"Qwen:{qwen.get('sentiment','?')} "
        if ollama_ok else "Ollama offline. "
    )

    rationale = (
        f"CNN {CLASSES[int(np.argmax(cnn))]} {np.max(cnn)*100:.0f}% | "
        f"{of_note}{news_note}→ {direction} {confidence:.1f}%"
    )

    return {
        "probs":      blended.tolist(),
        "direction":  direction,
        "confidence": confidence,
        "edge":       edge,
        "signals": {
            "cnn":          CLASSES[int(np.argmax(cnn))],
            "cnn_conf":     float(np.max(cnn)) * 100,
            "orderflow":    CLASSES[int(np.argmax(of_probs))],
            "fast_llm":     fast.get("sentiment",  "—"),
            "qwen_llm":     qwen.get("sentiment",  "—"),
            "deep_llm":     deep.get("direction",  "—"),
            "reason_llm":   reason.get("direction","—"),
            "reason_conv":  reason.get("conviction","—"),
            "ollama_ok":    ollama_ok,
        },
        "rationale": rationale,
    }
