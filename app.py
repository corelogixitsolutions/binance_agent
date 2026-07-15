"""
Chart Pattern Recognition Microservice
---------------------------------------
Accepts OHLCV candle data (the same shape n8n's "Get Klines" node already
produces after your "Code in JavaScript" node) and returns detected chart
patterns: double top/bottom, head & shoulders, triangles, and basic
support/resistance levels.

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000

Test:
    curl -X POST http://localhost:8000/analyze -H "Content-Type: application/json" -d @sample.json
"""

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
from scipy.signal import argrelextrema

app = FastAPI(title="Chart Pattern Recognition Service")


# ---------- Request / response models ----------

class Candle(BaseModel):
    open_time: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class AnalyzeRequest(BaseModel):
    symbol: str
    interval: Optional[str] = "5m"
    candles: List[Candle]


# ---------- Pattern detection helpers ----------

def get_extrema(values: np.ndarray, order: int = 5):
    """Return indices of local maxima and minima."""
    highs_idx = argrelextrema(values, np.greater_equal, order=order)[0]
    lows_idx = argrelextrema(values, np.less_equal, order=order)[0]
    # de-duplicate consecutive equal-value plateaus
    highs_idx = np.unique(highs_idx)
    lows_idx = np.unique(lows_idx)
    return highs_idx, lows_idx


def detect_double_top_bottom(closes: np.ndarray, highs_idx, lows_idx, tol=0.015):
    """Two peaks/troughs of similar height with a pullback between them."""
    result = {"double_top": False, "double_bottom": False, "details": None}

    if len(highs_idx) >= 2:
        i1, i2 = highs_idx[-2], highs_idx[-1]
        p1, p2 = closes[i1], closes[i2]
        if abs(p1 - p2) / max(p1, p2) < tol and i2 > i1:
            trough = closes[i1:i2].min() if i2 > i1 else None
            if trough is not None and trough < min(p1, p2) * (1 - tol):
                result["double_top"] = True
                result["details"] = {"peak1": float(p1), "peak2": float(p2), "trough": float(trough)}

    if len(lows_idx) >= 2:
        i1, i2 = lows_idx[-2], lows_idx[-1]
        p1, p2 = closes[i1], closes[i2]
        if abs(p1 - p2) / max(p1, p2) < tol and i2 > i1:
            peak = closes[i1:i2].max() if i2 > i1 else None
            if peak is not None and peak > max(p1, p2) * (1 + tol):
                result["double_bottom"] = True
                result["details"] = {"trough1": float(p1), "trough2": float(p2), "peak": float(peak)}

    return result


def detect_head_and_shoulders(closes: np.ndarray, highs_idx, tol=0.03):
    """Classic H&S: shoulder-head-shoulder where head > both shoulders,
    and shoulders are roughly equal height."""
    result = {"head_and_shoulders": False, "inverse_head_and_shoulders": False, "details": None}

    if len(highs_idx) >= 3:
        i1, i2, i3 = highs_idx[-3], highs_idx[-2], highs_idx[-1]
        left, head, right = closes[i1], closes[i2], closes[i3]
        if head > left and head > right and abs(left - right) / max(left, right) < tol:
            result["head_and_shoulders"] = True
            result["details"] = {"left_shoulder": float(left), "head": float(head), "right_shoulder": float(right)}

    lows_idx_local, _ = np.array([]), None  # placeholder, real inverse check below
    return result


def detect_inverse_head_and_shoulders(closes: np.ndarray, lows_idx, tol=0.03):
    result = {"inverse_head_and_shoulders": False, "details": None}
    if len(lows_idx) >= 3:
        i1, i2, i3 = lows_idx[-3], lows_idx[-2], lows_idx[-1]
        left, head, right = closes[i1], closes[i2], closes[i3]
        if head < left and head < right and abs(left - right) / max(left, right) < tol:
            result["inverse_head_and_shoulders"] = True
            result["details"] = {"left_shoulder": float(left), "head": float(head), "right_shoulder": float(right)}
    return result


def detect_triangle(closes: np.ndarray, highs_idx, lows_idx, min_points=3):
    """Fit a line through recent swing highs and recent swing lows.
    Converging slopes (one flat/down, one flat/up) => triangle."""
    result = {"triangle": None, "details": None}

    if len(highs_idx) < min_points or len(lows_idx) < min_points:
        return result

    recent_highs_idx = highs_idx[-min_points:]
    recent_lows_idx = lows_idx[-min_points:]

    high_slope = np.polyfit(recent_highs_idx, closes[recent_highs_idx], 1)[0]
    low_slope = np.polyfit(recent_lows_idx, closes[recent_lows_idx], 1)[0]

    flat_thresh = np.std(closes) * 0.002  # near-zero slope threshold, scaled to price volatility

    if abs(high_slope) < flat_thresh and low_slope > flat_thresh:
        result["triangle"] = "ascending"
    elif high_slope < -flat_thresh and abs(low_slope) < flat_thresh:
        result["triangle"] = "descending"
    elif high_slope < -flat_thresh and low_slope > flat_thresh:
        result["triangle"] = "symmetrical"

    if result["triangle"]:
        result["details"] = {"high_slope": float(high_slope), "low_slope": float(low_slope)}

    return result


def support_resistance(closes: np.ndarray, highs_idx, lows_idx, n=3):
    """Most recent n swing highs/lows as naive support/resistance levels."""
    resistance = sorted(set(round(float(closes[i]), 2) for i in highs_idx[-n:]), reverse=True)
    support = sorted(set(round(float(closes[i]), 2) for i in lows_idx[-n:]))
    return {"resistance": resistance, "support": support}


# ---------- Endpoint ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    if len(req.candles) < 20:
        return {"error": "Need at least 20 candles for reliable pattern detection", "patterns": {}}

    closes = np.array([c.close for c in req.candles])

    # order = how many candles on each side must be lower/higher to count as a swing point
    # smaller order = more sensitive/noisy, larger = smoother/fewer signals
    order = max(3, len(closes) // 20)
    highs_idx, lows_idx = get_extrema(closes, order=order)

    dt = detect_double_top_bottom(closes, highs_idx, lows_idx)
    hs = detect_head_and_shoulders(closes, highs_idx)
    ihs = detect_inverse_head_and_shoulders(closes, lows_idx)
    tri = detect_triangle(closes, highs_idx, lows_idx)
    sr = support_resistance(closes, highs_idx, lows_idx)

    # Roll everything into a single directional bias for easy voting in n8n
    bullish_patterns = []
    bearish_patterns = []

    if dt["double_bottom"]:
        bullish_patterns.append("double_bottom")
    if dt["double_top"]:
        bearish_patterns.append("double_top")
    if ihs["inverse_head_and_shoulders"]:
        bullish_patterns.append("inverse_head_and_shoulders")
    if hs["head_and_shoulders"]:
        bearish_patterns.append("head_and_shoulders")
    if tri["triangle"] == "ascending":
        bullish_patterns.append("ascending_triangle")
    if tri["triangle"] == "descending":
        bearish_patterns.append("descending_triangle")

    bias = "NEUTRAL"
    if len(bullish_patterns) > len(bearish_patterns):
        bias = "BULLISH"
    elif len(bearish_patterns) > len(bullish_patterns):
        bias = "BEARISH"

    return {
        "symbol": req.symbol,
        "interval": req.interval,
        "patterns": {
            "double_top": dt["double_top"],
            "double_bottom": dt["double_bottom"],
            "head_and_shoulders": hs["head_and_shoulders"],
            "inverse_head_and_shoulders": ihs["inverse_head_and_shoulders"],
            "triangle": tri["triangle"],
        },
        "support_resistance": sr,
        "bullish_patterns": bullish_patterns,
        "bearish_patterns": bearish_patterns,
        "pattern_bias": bias,
    }
