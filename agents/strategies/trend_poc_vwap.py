"""
TrendPOCVWAP — confluence 3 lớp:
1) TrendMA   : EMA21/50 + giá vs EMA200
2) Volume POC: rời POC rồi retest + reject
3) VWAP+EMA9 : bias VWAP + touch/reject EMA9

Tuned: short-only, min_score=2, rr=1.8, TF 1h+4h
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    from agents.strategies.base import BaseStrategy
    from core.models import Signal, Side
except Exception:
    from enum import Enum
    from dataclasses import dataclass, field
    from datetime import datetime

    class Side(str, Enum):
        LONG = "LONG"
        SHORT = "SHORT"

    @dataclass
    class Signal:
        symbol: str
        side: object
        entry: float
        sl: float
        tp: float
        confidence: float
        strategy: str
        reason: str = ""
        timeframe: str = ""
        timestamp: datetime = field(default_factory=datetime.utcnow)

        def risk_reward(self) -> float:
            risk = abs(self.entry - self.sl)
            return abs(self.tp - self.entry) / risk if risk else 0.0

    class BaseStrategy:
        name = "base"

        def __init__(self, params=None):
            self.params = params or {}

        def _ensure_columns(self, df):
            df = df.copy()
            for c in ("open", "high", "low", "close", "volume"):
                if c not in df.columns:
                    raise ValueError(c)
            return df


class TrendPOCVWAPStrategy(BaseStrategy):
    name = "TrendPOCVWAP"

    def __init__(self, params: dict = None):
        super().__init__(params)
        p = self.params or {}
        self.ema_fast = int(p.get("ema_fast", 21))
        self.ema_slow = int(p.get("ema_slow", 50))
        self.ema_trend = int(p.get("ema_trend", 200))
        self.ema9 = int(p.get("ema9", 9))
        self.vwap_window = int(p.get("vwap_window", 48))
        self.touch_pct = float(p.get("touch_pct", 0.0025))
        self.profile_bars = int(p.get("profile_bars", 48))
        self.n_bins = int(p.get("n_bins", 36))
        self.min_away_atr = float(p.get("min_away_atr", 0.7))
        self.min_poc_vol_share = float(p.get("min_poc_vol_share", 0.03))
        self.require_reject = bool(p.get("require_reject", True))
        self.min_score = int(p.get("min_score", 2))
        self.require_trend = bool(p.get("require_trend", True))
        self.require_poc = bool(p.get("require_poc", True))
        self.rr = float(p.get("rr", 1.8))
        self.min_rr = float(p.get("min_rr", 1.2))
        self.sl_buffer_atr = float(p.get("sl_buffer_atr", 0.55))
        self.atr_period = int(p.get("atr_period", 14))
        self.min_atr_pct = float(p.get("min_atr_pct", 0.0012))
        self.enable_long = bool(p.get("enable_long", False))
        self.enable_short = bool(p.get("enable_short", True))
        self.vol_filter = bool(p.get("vol_filter", False))
        self.vol_ma = int(p.get("vol_ma", 20))

    def _atr(self, df: pd.DataFrame) -> pd.Series:
        h, l, c = df["high"], df["low"], df["close"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        return tr.rolling(self.atr_period, min_periods=self.atr_period).mean()

    def _ema(self, s: pd.Series, n: int) -> pd.Series:
        return s.ewm(span=n, adjust=False).mean()

    def _vwap(self, df: pd.DataFrame) -> pd.Series:
        tp = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = df["volume"].astype(float).clip(lower=0)
        w = self.vwap_window
        num = (tp * vol).rolling(w, min_periods=max(10, w // 3)).sum()
        den = vol.rolling(w, min_periods=max(10, w // 3)).sum().replace(0, np.nan)
        return num / den

    def _poc(self, df: pd.DataFrame) -> Tuple[Optional[float], float]:
        window = df.iloc[-self.profile_bars :]
        if len(window) < max(20, self.profile_bars // 3):
            return None, 0.0
        lo, hi = float(window["low"].min()), float(window["high"].max())
        if hi <= lo:
            return None, 0.0
        bins = np.linspace(lo, hi, self.n_bins + 1)
        typical = ((window["high"] + window["low"] + window["close"]) / 3.0).values
        vol = window["volume"].astype(float).values
        hist, edges = np.histogram(typical, bins=bins, weights=vol)
        total = float(hist.sum())
        if total <= 0:
            return None, 0.0
        idx = int(np.argmax(hist))
        poc = float(0.5 * (edges[idx] + edges[idx + 1]))
        return poc, float(hist[idx] / total)

    def generate(self, df: pd.DataFrame, symbol: str, timeframe: str) -> List:
        df = self._ensure_columns(df)
        need = max(self.ema_trend + 5, self.profile_bars + 10, self.vwap_window + 5)
        if len(df) < need:
            return []

        atr = self._atr(df)
        a = float(atr.iloc[-1])
        if not np.isfinite(a) or a <= 0:
            return []
        close = float(df["close"].iloc[-1])
        if a / close < self.min_atr_pct:
            return []
        if self.vol_filter:
            vma = df["volume"].rolling(self.vol_ma).mean().iloc[-1]
            if vma and float(df["volume"].iloc[-1]) < 0.85 * float(vma):
                return []

        e21 = self._ema(df["close"], self.ema_fast)
        e50 = self._ema(df["close"], self.ema_slow)
        e200 = self._ema(df["close"], self.ema_trend)
        e9 = self._ema(df["close"], self.ema9)
        vwap = self._vwap(df)
        poc, poc_share = self._poc(df)
        poc_ok = poc is not None and poc_share >= self.min_poc_vol_share

        last, prev = df.iloc[-1], df.iloc[-2]
        c = float(last["close"])
        h, l = float(last["high"]), float(last["low"])
        e9v = float(e9.iloc[-1])
        vw = float(vwap.iloc[-1]) if np.isfinite(vwap.iloc[-1]) else c
        e21v, e50v, e200v = float(e21.iloc[-1]), float(e50.iloc[-1]), float(e200.iloc[-1])
        uptrend = c > e200v and e21v > e50v
        downtrend = c < e200v and e21v < e50v
        tol = c * self.touch_pct

        def try_side(side_name: str):
            score, tags = 0, []
            if side_name == "SHORT" and downtrend:
                score += 1
                tags.append("trend")
            elif side_name == "LONG" and uptrend:
                score += 1
                tags.append("trend")
            elif self.require_trend:
                return None

            if poc_ok:
                look = df.iloc[-(min(24, len(df) - 1)) : -1]
                if side_name == "SHORT":
                    was_below = bool((look["close"] < poc - self.min_away_atr * a).any())
                    touch = l <= poc + tol and h >= poc - tol
                    reject = (not self.require_reject) or (c < poc and c <= float(prev["close"]))
                    if was_below and touch and reject:
                        score += 1
                        tags.append("poc")
                else:
                    was_above = bool((look["close"] > poc + self.min_away_atr * a).any())
                    touch = h >= poc - tol and l <= poc + tol
                    reject = (not self.require_reject) or (c > poc and c >= float(prev["close"]))
                    if was_above and touch and reject:
                        score += 1
                        tags.append("poc")
            elif self.require_poc:
                return None

            if side_name == "SHORT":
                if c < vw and (l <= e9v + tol * 2) and c < e9v:
                    score += 1
                    tags.append("vwap_ema9")
            else:
                if c > vw and (h >= e9v - tol * 2) and c > e9v:
                    score += 1
                    tags.append("vwap_ema9")

            if score < self.min_score:
                return None
            if self.require_trend and "trend" not in tags:
                return None
            if self.require_poc and "poc" not in tags:
                return None

            if side_name == "SHORT":
                swing = float(df["high"].iloc[-12:].max())
                sl = max(swing, poc if poc_ok else swing) + self.sl_buffer_atr * a
                if sl <= c:
                    sl = c + self.sl_buffer_atr * a
                risk = sl - c
                tp = c - risk * self.rr
                side = Side.SHORT
            else:
                swing = float(df["low"].iloc[-12:].min())
                sl = min(swing, poc if poc_ok else swing) - self.sl_buffer_atr * a
                if sl >= c:
                    sl = c - self.sl_buffer_atr * a
                risk = c - sl
                tp = c + risk * self.rr
                side = Side.LONG
            if risk <= 0:
                return None
            rr = abs(tp - c) / risk
            if rr < self.min_rr:
                return None
            conf = min(0.55 + 0.12 * score, 0.92)
            reason = f"TPV score={score} " + "+".join(tags)
            try:
                return Signal(
                    symbol=symbol,
                    side=side,
                    entry=c,
                    sl=float(sl),
                    tp=float(tp),
                    confidence=conf,
                    strategy=self.name,
                    reason=reason,
                    timeframe=timeframe,
                )
            except TypeError:
                return Signal(
                    symbol=symbol,
                    side=side,
                    entry=c,
                    sl=float(sl),
                    tp=float(tp),
                    confidence=conf,
                    strategy=self.name,
                    timeframe=timeframe,
                )

        out = []
        if self.enable_short:
            s = try_side("SHORT")
            if s:
                out.append(s)
        if self.enable_long:
            s = try_side("LONG")
            if s:
                out.append(s)
        return out
