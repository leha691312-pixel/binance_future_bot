"""
Volume Profile + POC strategy (Trader Dale style)

Logic:
1. Build volume-at-price histogram over a lookback window (session/rolling).
2. POC = price level with highest volume.
3. Price must move AWAY from POC by min_away_atr * ATR.
4. First pullback to POC → entry (only first test while away).
5. LONG: price was above POC, returns to touch from above.
   SHORT: price was below POC, returns to touch from below.
6. Optional Value Area (VAH/VAL) filter: reject trades outside extreme.

SL: beyond POC +/- ATR buffer (or beyond VAL/VAH)
TP: RR * risk (Dale suggests ~1:1; we tune 1.2–1.8)
"""
from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from agents.strategies.base import BaseStrategy
from core.models import Signal, Side
try:
    from agents.strategies.regime_gate import detect_regime, allow_side
except Exception:
    try:
        from .regime_gate import detect_regime, allow_side
    except Exception:
        def detect_regime(df, **kw):
            return "range"
        def allow_side(regime, side):
            return True


class VolumeProfilePOCStrategy(BaseStrategy):
    name = "VolumeProfilePOC"

    def __init__(self, params: dict = None):
        super().__init__(params)
        p = self.params or {}
        self.profile_bars = int(p.get("profile_bars", 48))      # ~1 day on 15m, ~4d on 1h
        self.n_bins = int(p.get("n_bins", 36))
        self.value_area_pct = float(p.get("value_area_pct", 0.70))
        self.min_away_atr = float(p.get("min_away_atr", 0.7))  # must leave POC first
        self.touch_pct = float(p.get("touch_pct", 0.002))     # touch tolerance
        self.first_test_only = bool(p.get("first_test_only", False))
        self.use_va_filter = bool(p.get("use_va_filter", False))
        self.rr = float(p.get("rr", 1.6))
        self.min_rr = float(p.get("min_rr", 1.1))
        self.atr_period = int(p.get("atr_period", 14))
        self.sl_buffer_atr = float(p.get("sl_buffer_atr", 0.55))
        self.min_atr_pct = float(p.get("min_atr_pct", 0.001))
        self.enable_long = bool(p.get("enable_long", False))
        self.enable_short = bool(p.get("enable_short", True))
        self.require_reject_candle = bool(p.get("require_reject_candle", True))
        self.min_poc_vol_share = float(p.get("min_poc_vol_share", 0.04))  # POC must be meaningful
        # Regime gate (ADX + EMA200)
        self.regime_gate = bool(p.get("regime_gate", True))
        self.regime_adx_min = float(p.get("regime_adx_min", 22))
        self.regime_adx_range_max = float(p.get("regime_adx_range_max", 18))
        self.regime_block_range = bool(p.get("regime_block_range", True))

    def _atr(self, df: pd.DataFrame) -> pd.Series:
        h, l, c = df["high"], df["low"], df["close"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        return tr.rolling(self.atr_period, min_periods=self.atr_period).mean()

    def _volume_profile(
        self, df: pd.DataFrame
    ) -> Tuple[Optional[float], Optional[float], Optional[float], float]:
        """Returns poc, val, vah, poc_vol_share"""
        window = df.iloc[-self.profile_bars :]
        if len(window) < max(20, self.profile_bars // 3):
            return None, None, None, 0.0
        lo = float(window["low"].min())
        hi = float(window["high"].max())
        if hi <= lo or not np.isfinite(lo) or not np.isfinite(hi):
            return None, None, None, 0.0
        bins = np.linspace(lo, hi, self.n_bins + 1)
        # weight volume by how much of bar overlaps each bin (approx: use typical price)
        typical = ((window["high"] + window["low"] + window["close"]) / 3.0).values
        vol = window["volume"].astype(float).values
        hist, edges = np.histogram(typical, bins=bins, weights=vol)
        total = hist.sum()
        if total <= 0:
            return None, None, None, 0.0
        idx = int(np.argmax(hist))
        poc = float(0.5 * (edges[idx] + edges[idx + 1]))
        poc_share = float(hist[idx] / total)

        # Value area: expand from POC until value_area_pct of volume
        target = total * self.value_area_pct
        left = right = idx
        acc = hist[idx]
        while acc < target and (left > 0 or right < len(hist) - 1):
            left_vol = hist[left - 1] if left > 0 else -1
            right_vol = hist[right + 1] if right < len(hist) - 1 else -1
            if right_vol >= left_vol and right < len(hist) - 1:
                right += 1
                acc += hist[right]
            elif left > 0:
                left -= 1
                acc += hist[left]
            else:
                break
        val = float(edges[left])
        vah = float(edges[right + 1])
        return poc, val, vah, poc_share

    def _was_away_above(self, df: pd.DataFrame, poc: float, atr: float) -> bool:
        """Price traded clearly above POC recently (before last bar)."""
        look = df.iloc[-(min(24, len(df) - 1)) : -1]
        if look.empty:
            return False
        return bool((look["close"] > poc + self.min_away_atr * atr).any())

    def _was_away_below(self, df: pd.DataFrame, poc: float, atr: float) -> bool:
        look = df.iloc[-(min(24, len(df) - 1)) : -1]
        if look.empty:
            return False
        return bool((look["close"] < poc - self.min_away_atr * atr).any())

    def _first_touch_from_above(self, df: pd.DataFrame, poc: float) -> bool:
        """Current bar touches POC; previous bars after leaving were above."""
        last = df.iloc[-1]
        tol = poc * self.touch_pct
        touched = float(last["low"]) <= poc + tol and float(last["high"]) >= poc - tol
        if not touched:
            return False
        if not self.first_test_only:
            return True
        # scan back: after last time price was clearly above, no prior touch
        atr_series = self._atr(df)
        atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0
        if atr <= 0:
            return True
        away_level = poc + max(self.min_away_atr * atr, poc * self.touch_pct * 2)
        # find last bar that was away above
        for i in range(len(df) - 2, max(len(df) - 40, 0), -1):
            if float(df.iloc[i]["close"]) >= away_level:
                # between i+1 and -2: no touch of POC
                mid = df.iloc[i + 1 : -1]
                if mid.empty:
                    return True
                for _, r in mid.iterrows():
                    if float(r["low"]) <= poc + tol and float(r["high"]) >= poc - tol:
                        return False
                return True
        return False

    def _first_touch_from_below(self, df: pd.DataFrame, poc: float) -> bool:
        last = df.iloc[-1]
        tol = poc * self.touch_pct
        touched = float(last["low"]) <= poc + tol and float(last["high"]) >= poc - tol
        if not touched:
            return False
        if not self.first_test_only:
            return True
        atr_series = self._atr(df)
        atr = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0
        if atr <= 0:
            return True
        away_level = poc - max(self.min_away_atr * atr, poc * self.touch_pct * 2)
        for i in range(len(df) - 2, max(len(df) - 40, 0), -1):
            if float(df.iloc[i]["close"]) <= away_level:
                mid = df.iloc[i + 1 : -1]
                if mid.empty:
                    return True
                for _, r in mid.iterrows():
                    if float(r["low"]) <= poc + tol and float(r["high"]) >= poc - tol:
                        return False
                return True
        return False

    def generate(self, df: pd.DataFrame, symbol: str, timeframe: str) -> List[Signal]:
        df = self._ensure_columns(df)
        need = self.profile_bars + self.atr_period + 5
        if len(df) < need:
            return []

        # --- Regime gate (up / down / range) ---
        regime = "range"
        if self.regime_gate:
            regime = detect_regime(
                df,
                adx_min=self.regime_adx_min,
                adx_range_max=self.regime_adx_range_max,
                block_range=self.regime_block_range,
            )
            if regime == "range":
                return []
        # --------------------------------------

        atr_s = self._atr(df)
        atr = float(atr_s.iloc[-1]) if not pd.isna(atr_s.iloc[-1]) else 0.0
        last = df.iloc[-1]
        entry = float(last["close"])
        if atr <= 0 or atr / entry < self.min_atr_pct:
            return []

        poc, val, vah, poc_share = self._volume_profile(df)
        if poc is None or poc_share < self.min_poc_vol_share:
            return []

        signals: List[Signal] = []
        reject_bull = float(last["close"]) > float(last["open"])
        reject_bear = float(last["close"]) < float(last["open"])

        # LONG: was above, first touch from above
        if self.enable_long and ((not self.regime_gate) or allow_side(regime, "LONG")) and self._was_away_above(df, poc, atr) and self._first_touch_from_above(df, poc):
            if self.require_reject_candle and not reject_bull:
                pass
            else:
                if self.use_va_filter and val is not None and entry < val:
                    pass
                else:
                    sl = min(float(df["low"].iloc[-5:].min()), poc) - self.sl_buffer_atr * atr
                    if entry > sl:
                        risk = entry - sl
                        tp = entry + risk * self.rr
                        if risk > 0 and (tp - entry) / risk >= self.min_rr:
                            signals.append(
                                Signal(
                                    symbol=symbol,
                                    side=Side.LONG,
                                    entry=entry,
                                    sl=float(sl),
                                    tp=float(tp),
                                    confidence=min(0.85, 0.55 + poc_share),
                                    strategy=self.name,
                                    reason=f"POC_LONG first_test share={poc_share:.2f}",
                                    timeframe=timeframe,
                                    extra={"poc": poc, "val": val, "vah": vah},
                                )
                            )

        # SHORT: was below, first touch from below
        if self.enable_short and ((not self.regime_gate) or allow_side(regime, "SHORT")) and self._was_away_below(df, poc, atr) and self._first_touch_from_below(df, poc):
            if self.require_reject_candle and not reject_bear:
                pass
            else:
                if self.use_va_filter and vah is not None and entry > vah:
                    pass
                else:
                    sl = max(float(df["high"].iloc[-5:].max()), poc) + self.sl_buffer_atr * atr
                    if sl > entry:
                        risk = sl - entry
                        tp = entry - risk * self.rr
                        if risk > 0 and (entry - tp) / risk >= self.min_rr:
                            signals.append(
                                Signal(
                                    symbol=symbol,
                                    side=Side.SHORT,
                                    entry=entry,
                                    sl=float(sl),
                                    tp=float(tp),
                                    confidence=min(0.85, 0.55 + poc_share),
                                    strategy=self.name,
                                    reason=f"POC_SHORT first_test share={poc_share:.2f}",
                                    timeframe=timeframe,
                                    extra={"poc": poc, "val": val, "vah": vah},
                                )
                            )

        return signals[:1]
