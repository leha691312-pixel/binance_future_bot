Binance Futures Bot - COMPLETE package (merged history)
=====================================================

Includes (high level):
- Top-N by 24h volatility (not volume only)
- Protective TP LIMIT + SL STOP_MARKET; cancel algo/orphan on close/timeout
- reduceOnly close; min notional -4164; max qty -4005; leverage brackets -4028/-2027
- Dynamic risk; max-hold by style with position snapshot
- Structure TP helpers; signal refine (consensus/HTF/MTF/killzone)
- strategy_timeframes map; scanner parallel
- Discord: panel, !log, !strategy, !tf, !tfstrat, !ml, !params, !set, Hard Reset
- Strategies: SMC + Sarwa + scalp/day/swing confluences + VWAPEMA9 + Supertrend
  + LuxICT + TrendFibVWAP + LiqSweepPDSupertrend + VolumeProfilePOC + TrendPOCVWAP
  + regime_gate helper
- Config default: multi-regime (long+short + HTF + DayConfluence)
  presets/: portfolio_A and multi_regime yaml copies

Setup
-----
1. python -m venv venv && venv\Scripts\activate
2. pip install -r requirements.txt
3. copy .env.example .env  -> fill keys
4. Edit config/settings.yaml mode: testnet|live
5. python main.py

Python 3.10–3.12 recommended (not 3.13+).

Discord Hard Reset overwrites ALL local files including config from GitHub.
Keep a backup of settings.yaml / risk.yaml / .env before hard reset.

## Regime gate (2026-11-30)
TrendFibVWAP + VolumeProfilePOC call detect_regime/allow_side in generate().

