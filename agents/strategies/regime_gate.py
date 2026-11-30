"""ADX + EMA200 regime gate — tuned defaults adx_min=22, range=18."""
from __future__ import annotations
import numpy as np
import pandas as pd


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    up = h.diff()
    down = -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = pd.Series(tr, index=df.index).rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr.replace(0, np.nan)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    return dx.rolling(period).mean()


def detect_regime(
    df: pd.DataFrame,
    adx_min: float = 22.0,
    adx_range_max: float = 18.0,
    block_range: bool = True,
) -> str:
    if len(df) < 210:
        return "range"
    c = df["close"]
    e21 = c.ewm(span=21, adjust=False).mean()
    e50 = c.ewm(span=50, adjust=False).mean()
    e200 = c.ewm(span=200, adjust=False).mean()
    a = adx(df)
    av = float(a.iloc[-1]) if np.isfinite(a.iloc[-1]) else 0.0
    if block_range and av < adx_range_max:
        return "range"
    if adx_min > 0 and av < adx_min:
        return "range"
    px = float(c.iloc[-1])
    up = px > float(e200.iloc[-1]) and float(e21.iloc[-1]) > float(e50.iloc[-1])
    down = px < float(e200.iloc[-1]) and float(e21.iloc[-1]) < float(e50.iloc[-1])
    if up:
        return "up"
    if down:
        return "down"
    return "range"


def allow_side(regime: str, side: str) -> bool:
    if regime == "range":
        return False
    if regime == "up":
        return side == "LONG"
    if regime == "down":
        return side == "SHORT"
    return False
