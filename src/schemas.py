"""
schemas.py — Pydantic v2 models for the Carus AI FastAPI server.

These models define the shape of every request and response.
FastAPI reads them at startup and auto-generates:
  • Swagger UI   → http://localhost:8000/docs
  • ReDoc        → http://localhost:8000/redoc
  • OpenAPI JSON → http://localhost:8000/openapi.json
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class OllamaStatus(BaseModel):
    online: bool = Field(description="Whether the local Ollama daemon is reachable")
    models_loaded: List[str] = Field(
        default_factory=list,
        description="LLM model names that responded in the last cycle",
    )


class HealthResponse(BaseModel):
    status: str = Field(description="'ok' or 'degraded'")
    model_loaded: bool = Field(description="ML inference model is ready")
    ollama: OllamaStatus
    last_data_utc: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp of the most recent market bar fetched",
    )
    uptime_seconds: float = Field(description="Seconds since the API server started")

    model_config = {"json_schema_extra": {
        "example": {
            "status": "ok",
            "model_loaded": True,
            "ollama": {"online": True, "models_loaded": ["gemma2:2b", "qwen3.5:4b"]},
            "last_data_utc": "2026-07-06T14:00:00Z",
            "uptime_seconds": 342.1,
        }
    }}


# ---------------------------------------------------------------------------
# /signal  (individual signal sub-models)
# ---------------------------------------------------------------------------

class LLMSentiment(BaseModel):
    sentiment: Optional[str] = Field(default=None, description="'bullish' | 'bearish' | 'neutral'")
    direction: Optional[str] = Field(default=None, description="'UP' | 'DOWN' | 'SIDEWAYS'")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    key_driver: Optional[str] = Field(default=None)
    reasoning: Optional[str] = Field(default=None)
    timestamp: Optional[str] = Field(default=None, description="ISO-8601 UTC")


class SignalComponents(BaseModel):
    cnn: str = Field(description="CNN-LSTM direction: 'UP' | 'DOWN'")
    cnn_conf: float = Field(description="CNN-LSTM confidence 0-100%")
    orderflow: str = Field(description="Order-flow bias: 'UP' | 'DOWN' | 'SIDEWAYS'")
    fast_llm: Optional[str] = Field(default=None, description="gemma2:2b sentiment")
    qwen_llm: Optional[str] = Field(default=None, description="qwen3.5:4b sentiment")
    deep_llm: Optional[str] = Field(default=None, description="gemma4:e4b direction")
    reason_llm: Optional[str] = Field(default=None, description="deepseek-r1 direction")
    reason_conv: Optional[str] = Field(default=None, description="deepseek-r1 conviction level")
    ollama_ok: bool = Field(description="Whether Ollama LLMs contributed to this signal")


class OrderFlowDetail(BaseModel):
    in_bull_ob: bool
    in_bear_ob: bool
    bull_fvg_active: bool
    bear_fvg_active: bool
    dist_resistance_pct: Optional[float] = None
    dist_support_pct: Optional[float] = None


class TechnicalIndicators(BaseModel):
    rsi: Optional[float] = Field(default=None, description="RSI (0-100)")
    adx: Optional[float] = Field(default=None, description="ADX trend strength")
    atr_pct: Optional[float] = Field(default=None, description="ATR as % of price")


class ForecastCandle(BaseModel):
    step: int = Field(description="Bars ahead from now (H+1, H+2, …)")
    time: str = Field(description="ISO-8601 UTC timestamp of the forecast bar")
    pred: str = Field(description="Directional prediction: 'UP' | 'DOWN'")
    conf: float = Field(description="Decayed confidence (0-1)")
    open: float = Field(alias="o")
    high: float = Field(alias="h")
    low: float = Field(alias="l")
    close: float = Field(alias="c")
    arima_price: Optional[float] = None
    ci_lo: Optional[float] = Field(default=None, description="ARIMA 80% CI lower bound")
    ci_hi: Optional[float] = Field(default=None, description="ARIMA 80% CI upper bound")
    garch_vol: Optional[float] = Field(default=None, description="GARCH conditional volatility")

    model_config = {"populate_by_name": True}


class StatForecastInfo(BaseModel):
    fitted: bool
    arima_order: Optional[str] = None
    garch_order: Optional[str] = None
    hist_vol_pct: Optional[float] = None
    refit_in_bars: Optional[int] = None


class SignalResponse(BaseModel):
    symbol: str = Field(description="Tracked symbol key, e.g. 'XAUUSD'")
    timestamp_utc: str = Field(description="ISO-8601 UTC timestamp this signal was generated")
    timeframe: str = Field(description="Bar timeframe used for inference, e.g. '1h'")
    price: float = Field(description="Last close price")
    direction: str = Field(description="Ensemble direction: 'UP' | 'DOWN'")
    confidence: float = Field(description="Ensemble confidence 0-100%", ge=0, le=100)
    edge: float = Field(description="Edge over random 50% baseline, in percentage points")
    probs: List[float] = Field(description="[P_DOWN, P_UP] after blending all signals")
    rationale: str = Field(description="One-line human-readable rationale")
    signals: SignalComponents
    orderflow: OrderFlowDetail
    technicals: TechnicalIndicators
    forecast_path: List[ForecastCandle] = Field(
        description="ARIMA+GARCH forecast candles (H+1 … H+N)"
    )
    stat_forecast: StatForecastInfo
    pred_id: str = Field(description="Unique prediction ID (8-char UUID prefix)")

    model_config = {"json_schema_extra": {
        "example": {
            "symbol": "XAUUSD",
            "timestamp_utc": "2026-07-06T14:00:00Z",
            "timeframe": "1h",
            "price": 3342.50,
            "direction": "UP",
            "confidence": 61.2,
            "edge": 11.2,
            "probs": [0.388, 0.612],
            "rationale": "CNN UP 64% | In bull OB. News:bullish/Qwen:bullish → UP 61.2%",
            "signals": {
                "cnn": "UP", "cnn_conf": 64.0, "orderflow": "UP",
                "fast_llm": "bullish", "qwen_llm": "bullish",
                "deep_llm": "UP", "reason_llm": "UP", "reason_conv": "high",
                "ollama_ok": True,
            },
            "orderflow": {
                "in_bull_ob": True, "in_bear_ob": False,
                "bull_fvg_active": False, "bear_fvg_active": False,
                "dist_resistance_pct": 0.003, "dist_support_pct": 0.008,
            },
            "technicals": {"rsi": 58.4, "adx": 29.1, "atr_pct": 0.47},
            "forecast_path": [],
            "stat_forecast": {"fitted": True, "arima_order": "(2,1,2)", "garch_order": "(1,1)"},
            "pred_id": "a3f1b2c4",
        }
    }}


# ---------------------------------------------------------------------------
# /symbols
# ---------------------------------------------------------------------------

class SymbolInfo(BaseModel):
    key: str
    ticker: str
    display: str
    currency: str
    decimals: int
    asset_class: str


class SymbolsResponse(BaseModel):
    symbols: List[SymbolInfo]
    default: str


# ---------------------------------------------------------------------------
# /feedback  (outcome logging for self-trainer)
# ---------------------------------------------------------------------------

class FeedbackRequest(BaseModel):
    pred_id: str = Field(description="The pred_id from the /signal response")
    actual_direction: str = Field(description="'UP' or 'DOWN' — what the market actually did")
    notes: Optional[str] = Field(default=None, description="Optional free-text annotation")

    model_config = {"json_schema_extra": {
        "example": {
            "pred_id": "a3f1b2c4",
            "actual_direction": "UP",
            "notes": "Bar closed +0.4% as predicted",
        }
    }}


class FeedbackResponse(BaseModel):
    accepted: bool
    message: str


# ---------------------------------------------------------------------------
# /history
# ---------------------------------------------------------------------------

class PredictionRecord(BaseModel):
    pred_id: str
    timestamp: str
    direction: str
    confidence: Optional[float] = None
    price: Optional[float] = None
    outcome: Optional[str] = Field(default=None, description="'correct' | 'incorrect' | null")

    model_config = {"from_attributes": True}


class HistoryResponse(BaseModel):
    count: int
    records: List[PredictionRecord]
    recent_accuracy: Optional[float] = Field(
        default=None,
        description="Directional accuracy over the last N resolved predictions (0-1)",
    )


# ---------------------------------------------------------------------------
# WebSocket /stream  (message envelope)
# ---------------------------------------------------------------------------

class StreamMessage(BaseModel):
    event: str = Field(description="'signal' | 'error' | 'ping'")
    data: Optional[Dict[str, Any]] = None
    timestamp_utc: str
