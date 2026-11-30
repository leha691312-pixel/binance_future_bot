BINANCE FUTURE BOT — FULL (stable + regime + discord)
=====================================================
Ngày đóng gói: 2026-11-30

Đã gồm
------
• Toàn bộ code bot (main, agents, core, config, utils, …)
• TrendFibVWAP + VolumeProfilePOC: regime_gate gắn code (ADX 22/18)
• DayConfluence 1h, LiqSweepPDSupertrend 15m short
• settings.yaml + risk.yaml bộ ổn định multi-regime
• Discord: !tfstrat, panel, hard reset, strategy, log, …
• Order guard / risk_gate / ML collect / HTF bias

Cài mới
-------
1. Giải nén zip
2. Tạo .env (API key, Discord token, DISCORD_ALLOWED_IDS)
3. pip install -r requirements.txt
4. mode: testnet trong config/settings.yaml
5. python main.py

Cập nhật đè bot cũ
------------------
Backup .env + config → giải nén đè → giữ .env

Discord
-------
!panel  !status  !strategy  !tf  !tfstrat  !log  !restart

Chiến lược mặc định
-------------------
TrendFibVWAP (1h/4h long+short + regime)
VolumeProfilePOC (1h/4h + regime)
DayConfluence (1h)
LiqSweepPDSupertrend (15m short)

Risk: 0.5%/lệnh, max 6 pos, lev 5, daily loss 3%
