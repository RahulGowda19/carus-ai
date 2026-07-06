"""
api_server.py — FastAPI inference server for Carus AI.

Endpoints:
  GET  /health      system readiness + Ollama status
  GET  /signal      full ensemble prediction (Swagger-documented)
  GET  /symbols     list of tracked market symbols
  GET  /history     recent prediction log with accuracy metric
  POST /feedback    submit trade outcome → self-trainer
  WS   /stream      WebSocket: push new signal every refresh cycle

Interactive docs:
  Swagger UI  →  http://localhost:8000/docs
  ReDoc       →  http://localhost:8000/redoc

Run with:
  uvicorn src.api_server:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional

# ── add src/ to path so relative imports work when launched from project root ─
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from schemas import (
    FeedbackRequest,
    FeedbackResponse,
    ForecastCandle,
    HealthResponse,
    HistoryResponse,
    OllamaStatus,
    OrderFlowDetail,
    PredictionRecord,
    SignalComponents,
    SignalResponse,
    StatForecastInfo,
    StreamMessage,
    SymbolInfo,
    SymbolsResponse,
    TechnicalIndicators,
)

log = logging.getLogger("carus.api")

# ── FastAPI app with full metadata for Swagger ────────────────────────────────
app = FastAPI(
    title="Carus AI — Market Signal API",
    description=(
        "Real-time multi-signal trading predictions for XAUUSD, Nifty 50, and Sensex.\n\n"
        "**Signal stack**:\n"
        "- CNN-LSTM (50%) + Order Flow (18%) + 4 LLM tiers (32%)\n"
        "- ARIMA+GARCH statistical forecast path\n"
        "- Self-trainer: auto-fine-tunes every 40 labelled outcomes\n\n"
        "**Honest accuracy ceiling**: ~46–52% directional. Not financial advice."
    ),
    version="1.0.0",
    contact={"name": "Carus AI"},
    license_info={"name": "Private"},
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Server state ─────────────────────────────────────────────────────────────
_start_time = time.time()
_engine: Optional["InferenceEngine"] = None  # lazy-loaded on first request


# ── Lazy engine loader ────────────────────────────────────────────────────────

def _get_engine() -> "InferenceEngine":
    global _engine
    if _engine is None:
        from inference_engine import InferenceEngine
        _engine = InferenceEngine()
    return _engine


# ── Startup event ─────────────────────────────────────────────────────────────

@app.on_event("startup")
async def _startup():
    log.info("Carus AI API server starting up…")
    # Pre-warm the engine in the background so the first /signal is fast
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _get_engine)


# ═════════════════════════════════════════════════════════════════════════════
# GET /health
# ═════════════════════════════════════════════════════════════════════════════

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
    tags=["System"],
)
def health() -> HealthResponse:
    """
    Returns the readiness of all subsystems:
    - ML model loaded status
    - Ollama LLM daemon reachability
    - Last market data timestamp
    - Server uptime
    """
    engine = _get_engine()
    ollama_ok = engine.sentiment_mgr is not None and engine.sentiment_mgr.state.get("ollama_ok", False)
    models_loaded = []
    if ollama_ok:
        state = engine.sentiment_mgr.state
        for name, key in [("gemma2:2b", "fast"), ("qwen3.5:4b", "qwen"),
                          ("gemma4:e4b", "deep"), ("deepseek-r1", "reason")]:
            if state.get(key, {}).get("timestamp"):
                models_loaded.append(name)

    return HealthResponse(
        status="ok" if engine.model_ready else "degraded",
        model_loaded=engine.model_ready,
        ollama=OllamaStatus(online=ollama_ok, models_loaded=models_loaded),
        last_data_utc=engine.last_data_utc,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


# ═════════════════════════════════════════════════════════════════════════════
# GET /signal
# ═════════════════════════════════════════════════════════════════════════════

@app.get(
    "/signal",
    response_model=SignalResponse,
    summary="Get the latest ensemble trading signal",
    tags=["Signals"],
)
def get_signal(
    symbol: str = Query(default="XAUUSD", description="Symbol key from /symbols"),
    tf: str = Query(default="1h", description="Timeframe: '5m' | '15m' | '30m' | '1h'"),
    forecast_steps: int = Query(default=10, ge=1, le=40, description="ARIMA forecast candles"),
) -> SignalResponse:
    """
    Run the full inference pipeline and return an ensemble signal.

    **Signal weights**:
    | Source | Weight |
    |---|---|
    | CNN-LSTM technical | 50% |
    | Order flow (OB/FVG/levels) | 18% |
    | gemma2:2b fast LLM | 10% |
    | qwen3.5:4b mid LLM | 10% |
    | gemma4:e4b deep LLM | 7% |
    | deepseek-r1 reasoning | 5% |

    Returns direction (`UP`/`DOWN`), confidence, ARIMA+GARCH forecast path,
    order-flow detail, and a unique `pred_id` to use with `/feedback`.
    """
    VALID_TF = {"5m", "15m", "30m", "1h"}
    if tf not in VALID_TF:
        raise HTTPException(status_code=422, detail=f"tf must be one of {sorted(VALID_TF)}")

    engine = _get_engine()
    if not engine.model_ready:
        raise HTTPException(status_code=503, detail="Inference model not yet loaded")

    try:
        result = engine.run_inference(symbol_key=symbol, tf_key=tf, forecast_steps=forecast_steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        log.exception("Inference error")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    return _build_signal_response(result, symbol, tf)


def _build_signal_response(r: dict, symbol: str, tf: str) -> SignalResponse:
    """Convert the raw inference dict into the typed Pydantic response."""
    ens = r["ensemble"]
    last_row = r["last_row"]
    path_raw = r.get("forecast_path", [])
    sf_status = r.get("stat_forecast", {})

    forecast_candles = [
        ForecastCandle(
            step=p["step"],
            time=p["time"].isoformat() if hasattr(p["time"], "isoformat") else str(p["time"]),
            pred=p["pred"],
            conf=round(float(p["conf"]), 4),
            o=round(float(p["o"]), 2),
            h=round(float(p["h"]), 2),
            l=round(float(p["l"]), 2),
            c=round(float(p["c"]), 2),
            arima_price=round(float(p["arima_price"]), 2) if p.get("arima_price") else None,
            ci_lo=round(float(p["ci_lo"]), 2) if p.get("ci_lo") else None,
            ci_hi=round(float(p["ci_hi"]), 2) if p.get("ci_hi") else None,
            garch_vol=round(float(p["garch_vol"]), 6) if p.get("garch_vol") else None,
        )
        for p in path_raw
    ]

    sigs = ens["signals"]
    return SignalResponse(
        symbol=symbol,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        timeframe=tf,
        price=round(float(r["price"]), 2),
        direction=ens["direction"],
        confidence=round(float(ens["confidence"]), 2),
        edge=round(float(ens["edge"]), 2),
        probs=[round(float(p), 4) for p in ens["probs"]],
        rationale=ens["rationale"],
        signals=SignalComponents(
            cnn=sigs["cnn"],
            cnn_conf=round(float(sigs["cnn_conf"]), 1),
            orderflow=sigs["orderflow"],
            fast_llm=str(sigs.get("fast_llm")) if sigs.get("fast_llm") else None,
            qwen_llm=str(sigs.get("qwen_llm")) if sigs.get("qwen_llm") else None,
            deep_llm=str(sigs.get("deep_llm")) if sigs.get("deep_llm") else None,
            reason_llm=str(sigs.get("reason_llm")) if sigs.get("reason_llm") else None,
            reason_conv=str(sigs.get("reason_conv")) if sigs.get("reason_conv") else None,
            ollama_ok=bool(sigs.get("ollama_ok", False)),
        ),
        orderflow=OrderFlowDetail(
            in_bull_ob=bool(last_row.get("in_bull_ob", False)),
            in_bear_ob=bool(last_row.get("in_bear_ob", False)),
            bull_fvg_active=bool(last_row.get("bull_fvg_active", False)),
            bear_fvg_active=bool(last_row.get("bear_fvg_active", False)),
            dist_resistance_pct=_safe_float(last_row.get("dist_resistance_pct")),
            dist_support_pct=_safe_float(last_row.get("dist_support_pct")),
        ),
        technicals=TechnicalIndicators(
            rsi=_safe_float(last_row.get("rsi")),
            adx=_safe_float(last_row.get("adx")),
            atr_pct=_safe_float(last_row.get("atr_pct")),
        ),
        forecast_path=forecast_candles,
        stat_forecast=StatForecastInfo(
            fitted=bool(sf_status.get("fitted", False)),
            arima_order=sf_status.get("arima_order"),
            garch_order=sf_status.get("garch_order"),
            hist_vol_pct=_safe_float(sf_status.get("hist_vol_pct")),
            refit_in_bars=sf_status.get("refit_in_bars"),
        ),
        pred_id=r["pred_id"],
    )


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return round(f, 6) if f == f else None  # nan guard
    except (TypeError, ValueError):
        return None


# ═════════════════════════════════════════════════════════════════════════════
# GET /symbols
# ═════════════════════════════════════════════════════════════════════════════

@app.get(
    "/symbols",
    response_model=SymbolsResponse,
    summary="List all tracked market symbols",
    tags=["System"],
)
def get_symbols() -> SymbolsResponse:
    """
    Returns all symbols currently in the Carus AI registry with their
    display names, tickers, and currency metadata.
    """
    import symbols as sym
    return SymbolsResponse(
        symbols=[
            SymbolInfo(
                key=s["key"],
                ticker=s["ticker"],
                display=s["display"],
                currency=s["currency"],
                decimals=s["decimals"],
                asset_class=sym.get(s["key"]).asset_class,
            )
            for s in sym.as_public_list()
        ],
        default=sym.DEFAULT_SYMBOL,
    )


# ═════════════════════════════════════════════════════════════════════════════
# GET /history
# ═════════════════════════════════════════════════════════════════════════════

@app.get(
    "/history",
    response_model=HistoryResponse,
    summary="Recent prediction log",
    tags=["Signals"],
)
def get_history(
    n: int = Query(default=20, ge=1, le=200, description="Number of recent predictions to return"),
) -> HistoryResponse:
    """
    Returns the last `n` predictions from `logs/predictions.jsonl`,
    including any resolved outcomes and the recent directional accuracy.
    """
    try:
        from self_trainer import get_logger
        pred_logger = get_logger()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Self-trainer unavailable: {exc}")

    records_raw = pred_logger.get_recent(n) if hasattr(pred_logger, "get_recent") else []
    records = [
        PredictionRecord(
            pred_id=r.get("pred_id", "?"),
            timestamp=r.get("timestamp", ""),
            direction=r.get("direction", "?"),
            confidence=_safe_float(r.get("confidence")),
            price=_safe_float(r.get("price")),
            outcome=r.get("outcome"),
        )
        for r in records_raw
    ]

    accuracy = pred_logger.recent_accuracy(min(n, 50))
    recent_acc = round(float(accuracy), 4) if accuracy == accuracy else None  # nan guard

    return HistoryResponse(
        count=len(records),
        records=records,
        recent_accuracy=recent_acc,
    )


# ═════════════════════════════════════════════════════════════════════════════
# POST /feedback
# ═════════════════════════════════════════════════════════════════════════════

@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Submit trade outcome for self-trainer",
    tags=["Signals"],
)
def post_feedback(body: FeedbackRequest) -> FeedbackResponse:
    """
    Record the actual market direction for a previous prediction.

    The self-trainer uses these outcomes to measure rolling accuracy
    and auto-retrain the model after every 40 new resolved predictions.

    `actual_direction` must be `'UP'` or `'DOWN'`.
    """
    if body.actual_direction not in ("UP", "DOWN"):
        raise HTTPException(
            status_code=422,
            detail="actual_direction must be 'UP' or 'DOWN'",
        )
    try:
        from self_trainer import get_logger
        pred_logger = get_logger()
        if hasattr(pred_logger, "log_outcome"):
            pred_logger.log_outcome(
                pred_id=body.pred_id,
                actual=body.actual_direction,
                notes=body.notes or "",
            )
        else:
            # Graceful fallback if method not yet implemented
            log.warning("log_outcome not available on pred_logger; skipping")

        return FeedbackResponse(accepted=True, message="Outcome recorded. Thank you.")
    except Exception as exc:
        log.exception("Feedback error")
        raise HTTPException(status_code=500, detail=str(exc))


# ═════════════════════════════════════════════════════════════════════════════
# WS /stream
# ═════════════════════════════════════════════════════════════════════════════

@app.websocket("/stream")
async def websocket_stream(
    websocket: WebSocket,
    symbol: str = "XAUUSD",
    tf: str = "1h",
    interval: int = 60,
):
    """
    **WebSocket endpoint** — push a new signal JSON every `interval` seconds.

    Connect with:
    ```
    ws://localhost:8000/stream?symbol=XAUUSD&tf=1h&interval=60
    ```

    Each message is a `StreamMessage` envelope:
    ```json
    { "event": "signal", "data": { ...SignalResponse... }, "timestamp_utc": "..." }
    ```

    Sends a `ping` keep-alive every 30 seconds between signal cycles.
    """
    await websocket.accept()
    log.info("WebSocket client connected: symbol=%s tf=%s interval=%s", symbol, tf, interval)

    interval = max(15, min(int(interval), 3600))
    ping_every = 30  # seconds
    last_ping = time.time()

    try:
        while True:
            # ── compute signal ───────────────────────────────────────────────
            try:
                engine = _get_engine()
                result = engine.run_inference(symbol_key=symbol, tf_key=tf, forecast_steps=10)
                signal = _build_signal_response(result, symbol, tf)
                msg = StreamMessage(
                    event="signal",
                    data=signal.model_dump(by_alias=True),
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                )
            except Exception as exc:
                log.exception("WS inference error")
                msg = StreamMessage(
                    event="error",
                    data={"detail": str(exc)},
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                )

            await websocket.send_text(msg.model_dump_json())

            # ── sleep loop with ping keep-alive ──────────────────────────────
            elapsed = 0
            while elapsed < interval:
                await asyncio.sleep(1)
                elapsed += 1
                if time.time() - last_ping >= ping_every:
                    ping = StreamMessage(
                        event="ping",
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    )
                    await websocket.send_text(ping.model_dump_json())
                    last_ping = time.time()

    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")


# ═════════════════════════════════════════════════════════════════════════════
# Root redirect
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/", include_in_schema=False)
def root():
    return JSONResponse({
        "name": "Carus AI Signal API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
        "endpoints": ["/health", "/signal", "/symbols", "/history", "/feedback", "/stream"],
    })


# ═════════════════════════════════════════════════════════════════════════════
# Dev entry point
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
