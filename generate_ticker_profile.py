import argparse
import datetime
import json
import math
import os
import re
import sys
import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf

# ==============================================================================
# 1. CONFIGURATION (Set via Environment Variables / GitHub Secrets or Edit Here)
# ==============================================================================
PERSONALITY_SHEET_ID = os.environ.get(
    "PERSONALITY_SHEET_ID", "1exvpMb_y2uV40lELw8EwsKX2SUPhKtqynXnt-kIoQ78"
)
PERSONALITY_WEBHOOK_URL = os.environ.get(
    "PERSONALITY_WEBHOOK_URL", "https://script.google.com/macros/s/AKfycby4EaaZYT0o_29lD4adikUAL9a0SKp7Ofllhn5YJF-JaSO9Wd0yEsX2cJAhyHDdRFt8/exec"
)

# Representative Sector / Theme ETFs for Leading Group Check (even when SPY/QQQ lag)
SECTOR_ETFS = {
    "Biotech / Healthcare": "XBI",
    "Semiconductors": "SMH",
    "Software / Cloud": "IGV",
    "Cybersecurity": "CIBR",
    "Aerospace & Defense": "ITA",
    "Metals & Mining": "XME",
    "Energy / Oil & Gas": "XLE",
    "Financials": "XLF",
    "Industrials": "XLI",
    "Consumer Discretionary": "XLY",
    "Homebuilders": "ITB",
}


# ==============================================================================
# 2. SHEET INPUT READER & DATA LOADERS
# ==============================================================================
def _clean_num(val, default: float) -> float:
    """Strips currency symbols, commas, percent signs, and whitespace safely."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    cleaned = re.sub(r"[^0-9.\-]", "", str(val))
    try:
        return float(cleaned) if cleaned else default
    except ValueError:
        return default


def _parse_pct(val, default: float) -> float:
    """Parses percentage strings like '0.60%' -> 0.006 or raw decimals like '0.006' -> 0.006."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    s = str(val).strip()
    num = _clean_num(s, default)
    if "%" in s or num >= 0.25:
        return num / 100.0
    return num


def fetch_sheet_inputs(sheet_id: str) -> dict:
    """Reads control panel parameters directly from Ticker_Input tab via CSV export."""
    defaults = {
        "ticker": "NVDA",
        "nlv": 10000.0,
        "pilot_risk_pct": 0.006,
        "max_stop_pct": 0.02,
        "addon_risk_pct": 0.008,
        "lookback_years": 3,
        "source_5m": "yfinance",
    }
    if not sheet_id or "YOUR_" in sheet_id:
        return defaults

    if "/d/" in sheet_id:
        sheet_id = sheet_id.split("/d/")[1].split("/")[0]

    url = (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}"
        "/gviz/tq?tqx=out:csv&sheet=Ticker_Input"
    )
    try:
        df = pd.read_csv(url, header=None)
        kv = {}
        for _, row in df.iterrows():
            k = str(row.iloc[0]).strip().lower()
            v = row.iloc[1] if len(row) > 1 else None
            if k and k != "nan":
                kv[k] = v

        def lookup(prefix: str):
            for k, v in kv.items():
                if k.startswith(prefix):
                    return v
            return None

        t_val = lookup("target ticker")
        if t_val is not None and str(t_val).strip().upper() not in ("", "NAN"):
            defaults["ticker"] = str(t_val).strip().upper()

        defaults["nlv"] = _clean_num(lookup("account nlv"), defaults["nlv"])
        defaults["pilot_risk_pct"] = _parse_pct(lookup("pilot risk (%"), defaults["pilot_risk_pct"])
        defaults["max_stop_pct"] = _parse_pct(lookup("max stop cap"), defaults["max_stop_pct"])
        defaults["addon_risk_pct"] = _parse_pct(lookup("add-on risk"), defaults["addon_risk_pct"])
        defaults["lookback_years"] = int(_clean_num(lookup("daily lookback"), defaults["lookback_years"]))

        src_val = lookup("5-min data source")
        if src_val is not None:
            defaults["source_5m"] = "ibkr" if "ibkr" in str(src_val).lower() else "yfinance"
    except Exception as exc:
        print(f"Warning: Could not read Ticker_Input from Sheet ({exc}). Using defaults.")
    return defaults


def clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    """Flattens MultiIndex columns from yfinance if present and drops NaN rows."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return out


def load_daily_data(ticker: str, years: int = 3) -> pd.DataFrame:
    """Downloads multi-year daily OHLCV bars and computes all indicators & angles."""
    period_str = f"{max(2, years + 1)}y"
    raw = yf.download(ticker, period=period_str, interval="1d", auto_adjust=True, progress=False)
    df = clean_yf_df(raw)
    if len(df) < 60:
        raise ValueError(f"Insufficient daily history for {ticker} ({len(df)} bars).")

    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    # Moving Averages (6/10/20 EMA + 50/150/200 SMA)
    df["EMA6"] = c.ewm(span=6, adjust=False).mean()
    df["EMA10"] = c.ewm(span=10, adjust=False).mean()
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA21"] = c.ewm(span=21, adjust=False).mean()
    df["SMA50"] = c.rolling(50).mean()
    df["SMA150"] = c.rolling(150).mean()
    df["SMA200"] = c.rolling(200).mean()

    # True Range, ATR(10), ATR(14), 20D ADR%
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    df["ATR10"] = tr.rolling(10).mean()
    df["ATR14"] = tr.rolling(14).mean()
    df["ADR20_pct"] = ((h / l).rolling(20).mean() - 1.0) * 100.0

    # Volume & Candle Metrics
    df["V_SMA20"] = v.rolling(20).mean()
    df["DDV20"] = (c * v).rolling(20).mean()
    df["Daily_Range"] = h - l
    df["Close_Loc"] = (c - l) / df["Daily_Range"].replace(0, np.nan)
    df["Pct_Chg"] = c.pct_change()

    # Scale-Invariant ATR-Normalized MA Angles (Matches KID v6.9 exactly)
    df["Ang_6E"] = np.degrees(np.arctan((df["EMA6"] - df["EMA6"].shift(5)) / (5.0 * df["ATR14"])))
    df["Ang_10E"] = np.degrees(np.arctan((df["EMA10"] - df["EMA10"].shift(5)) / (5.0 * df["ATR14"])))
    df["Ang_20E"] = np.degrees(np.arctan((df["EMA20"] - df["EMA20"].shift(5)) / (5.0 * df["ATR14"])))
    df["Ang_50S"] = np.degrees(np.arctan((df["SMA50"] - df["SMA50"].shift(10)) / (10.0 * df["ATR14"])))

    # 50-SMA ATR Extension
    df["Ext_50_ATR"] = (c - df["SMA50"]) / df["ATR14"]
    df["Ext_50_Pct"] = ((c - df["SMA50"]) / df["SMA50"]) * 100.0

    # Anchored VWAP pinned to most recent major volume/gap anchor in trailing 60 days
    recent = df.iloc[-60:].copy()
    vol_ratio = recent["Volume"] / recent["V_SMA20"].replace(0, np.nan)
    anchor_candidates = recent[(vol_ratio >= 2.0) & (recent["Pct_Chg"] >= 0.03)]
    anchor_idx = anchor_candidates.index[-1] if not anchor_candidates.empty else recent.index[0]
    avwap_slice = df.loc[anchor_idx:].copy()
    tp = (avwap_slice["High"] + avwap_slice["Low"] + avwap_slice["Close"]) / 3.0
    avwap_series = (tp * avwap_slice["Volume"]).cumsum() / avwap_slice["Volume"].cumsum()
    df["AVWAP"] = avwap_series
    df["AVWAP_Anchor_Date"] = anchor_idx.strftime("%Y-%m-%d")

    return df


def load_5m_data(ticker: str, source: str = "yfinance") -> pd.DataFrame:
    """Loads 5-minute intraday bars (60d via yfinance, or 1y via local IBKR TWS/Gateway)."""
    if source == "ibkr":
        try:
            from ib_insync import IB, Stock  # Optional local dependency

            ib = IB()
            ib.connect("127.0.0.1", 7496, clientId=42, timeout=4)
            contract = Stock(ticker, "SMART", "USD")
            bars = ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr="1 Y",
                barSizeSetting="5 mins",
                whatToShow="TRADES",
                useRTH=True,
                formatDate=1,
            )
            ib.disconnect()
            df5 = pd.DataFrame(bars)[["date", "open", "high", "low", "close", "volume"]]
            df5.columns = ["Datetime", "Open", "High", "Low", "Close", "Volume"]
            df5["Datetime"] = pd.to_datetime(df5["Datetime"])
            df5 = df5.set_index("Datetime")
            return df5
        except Exception as exc:
            print(f"IBKR fallback to yfinance 60d ({exc})")

    raw5 = yf.download(ticker, period="60d", interval="5m", auto_adjust=True, progress=False)
    df5 = clean_yf_df(raw5)
    if df5.empty:
        return df5

    # Convert to US/Eastern and filter regular trading hours (09:30 - 16:00 ET)
    if df5.index.tz is None:
        df5.index = df5.index.tz_localize("UTC").tz_convert("America/New_York")
    else:
        df5.index = df5.index.tz_convert("America/New_York")
    df5 = df5.between_time("09:30", "15:55").copy()

    # 5-Minute 6/20 EMA and 6/20 MACD (Signal = 9 EMA of MACD line)
    c5 = df5["Close"]
    df5["EMA6_5m"] = c5.ewm(span=6, adjust=False).mean()
    df5["EMA20_5m"] = c5.ewm(span=20, adjust=False).mean()
    df5["MACD_6_20"] = df5["EMA6_5m"] - df5["EMA20_5m"]
    df5["MACD_Sig"] = df5["MACD_6_20"].ewm(span=9, adjust=False).mean()
    return df5


# ==============================================================================
# 3. 7-EDGE MACRO, BREADTH, GROUP & RS EVALUATOR
# ==============================================================================
def evaluate_7_edges(ticker: str, df: pd.DataFrame) -> dict:
    """Evaluates your 7 edges, keeping Leading Group discovery active even if SPY/QQQ lag."""
    benchmarks = ["SPY", "QQQ"] + list(SECTOR_ETFS.values())
    b_raw = yf.download(benchmarks, period="1y", interval="1d", auto_adjust=True, progress=False)["Close"]
    b_raw = b_raw.dropna(how="all")

    # Edge 1: Index Trend Health (SPY & QQQ > 200 SMA, 20 EMA & 50 SMA rising)
    index_healthy = True
    index_notes = []
    for idx_sym in ["SPY", "QQQ"]:
        s = b_raw[idx_sym].dropna()
        ema20 = s.ewm(span=20, adjust=False).mean()
        sma50 = s.rolling(50).mean()
        sma200 = s.rolling(200).mean()
        ok = (
            s.iloc[-1] > sma200.iloc[-1]
            and ema20.iloc[-1] > ema20.iloc[-6]
            and sma50.iloc[-1] > sma50.iloc[-6]
        )
        if not ok:
            index_healthy = False
        index_notes.append(f"{idx_sym}:{'UP' if ok else 'CHOP'}")

    # Edge 2 & 3: Neutral Breadth & Uncrowded Positioning Proxy
    qqq_s = b_raw["QQQ"].dropna()
    qqq_ext = (qqq_s.iloc[-1] / qqq_s.rolling(50).mean().iloc[-1]) - 1.0
    breadth_neutral = -0.04 <= qqq_ext <= 0.08
    positioning_clean = qqq_ext < 0.09

    # Edge 4 & 5: Relative Strength vs QQQ & SPY (1M)
    t_ret_21 = (df["Close"].iloc[-1] / df["Close"].iloc[-22]) - 1.0
    qqq_ret_21 = (qqq_s.iloc[-1] / qqq_s.iloc[-22]) - 1.0
    spy_s = b_raw["SPY"].dropna()
    spy_ret_21 = (spy_s.iloc[-1] / spy_s.iloc[-22]) - 1.0
    rs_qqq_ok = t_ret_21 > qqq_ret_21
    rs_spy_ok = t_ret_21 > spy_ret_21

    # Edge 6: Leading Group / Sector ETF Check (Active even when SPY/QQQ fail Trend Health)
    etf_scores = []
    for label, etf in SECTOR_ETFS.items():
        if etf not in b_raw.columns:
            continue
        es = b_raw[etf].dropna()
        if len(es) < 65:
            continue
        r21 = (es.iloc[-1] / es.iloc[-22]) - 1.0
        r63 = (es.iloc[-1] / es.iloc[-64]) - 1.0
        above_50 = es.iloc[-1] > es.rolling(50).mean().iloc[-1]
        corr = df["Close"].pct_change().iloc[-63:].corr(es.pct_change().iloc[-63:])
        etf_scores.append(
            {
                "label": label,
                "etf": etf,
                "r21": r21,
                "r63": r63,
                "above_50": above_50,
                "corr": 0.0 if np.isnan(corr) else corr,
            }
        )

    etf_df = pd.DataFrame(etf_scores).sort_values(by="r21", ascending=False).reset_index(drop=True)
    best_match = etf_df.sort_values(by="corr", ascending=False).iloc[0]
    match_rank = int(etf_df[etf_df["etf"] == best_match["etf"]].index[0]) + 1
    top_3_etfs = ", ".join(
        [f"{r['etf']}({r['r21']*100:+.1f}%)" for _, r in etf_df.head(3).iterrows()]
    )
    leading_group_ok = (match_rank <= 4) and bool(best_match["above_50"])

    # Edge 7: Tight Coil / VCP / DEP Setup Presence on Daily Chart
    last = df.iloc[-1]
    prev = df.iloc[-2]
    is_tight_bar = (last["Daily_Range"] <= 0.60 * last["ATR10"]) or (
        last["High"] <= prev["High"] and last["Low"] >= prev["Low"]
    )
    vol_dry = last["Volume"] <= 0.80 * last["V_SMA20"]
    setup_ready = bool(is_tight_bar or vol_dry)

    edges_passed = sum(
        [
            index_healthy,
            breadth_neutral,
            positioning_clean,
            rs_qqq_ok,
            rs_spy_ok,
            leading_group_ok,
            setup_ready,
        ]
    )

    summary_str = (
        f"{edges_passed}/7 Active ({'/'.join(index_notes)} | "
        f"Group {best_match['etf']} #{match_rank} [{best_match['r21']*100:+.1f}% 1M] | "
        f"Top Groups: {top_3_etfs})"
    )
    return {
        "edges_passed": edges_passed,
        "summary_str": summary_str,
        "matched_etf": best_match["etf"],
        "match_rank": match_rank,
        "top_3_etfs": top_3_etfs,
    }


# ==============================================================================
# 4. DAILY "TICKER PERSONALITY" PROFILER (3–5 YEARS STAGE-2 SWINGS)
# ==============================================================================
def classify_angle_regime(a6: float, a10: float, a20: float, a50: float) -> str:
    """Matches KID v6.9 angle classification rules."""
    if a6 < -8.0 or a10 < -8.0 or a20 < -6.0 or a50 < -4.0:
        return "Declining Overhead"
    if a6 > 35.0 or a10 > 35.0 or a20 > 30.0 or a50 > 18.0:
        return "Steep / Overheated"
    if a6 >= 12.0 and a10 >= 12.0 and a20 >= 10.0 and a50 >= 6.0:
        return "Sweet-Spot Pitch"
    if (-5.0 <= a6 <= 8.0) and (-5.0 <= a10 <= 8.0) and (-4.0 <= a20 <= 7.0) and (-3.0 <= a50 <= 6.0):
        return "Coiled Launchpad"
    return "Transitional / Mixed"


def analyze_daily_personality(df: pd.DataFrame, lookback_years: int = 3) -> dict:
    """Profiles historical Stage-2 pullback behavior across 6E, 10E, 20E, and 50S."""
    bars = min(len(df) - 1, lookback_years * 252)
    sub = df.iloc[-bars:].copy().reset_index(drop=True)

    ma_configs = [
        ("6 EMA", "EMA6", "Ang_6E"),
        ("10 EMA", "EMA10", "Ang_10E"),
        ("20 EMA", "EMA20", "Ang_20E"),
        ("50 SMA", "SMA50", "Ang_50S"),
    ]

    ma_rows = []
    dna_stats = {}

    for label, col, ang_col in ma_configs:
        surf_cnt = 0
        undercut_recov_cnt = 0
        fail_cnt = 0

        i = 50
        while i < len(sub) - 16:
            row = sub.iloc[i]
            if not (row["Close"] > row["SMA50"] and row["SMA50"] > row["SMA200"]):
                i += 1
                continue

            dist_atr = (row["Low"] - row[col]) / row["ATR14"]
            if dist_atr <= 0.50:
                prior_high = sub["High"].iloc[max(0, i - 15) : i + 1].max()
                fwd = sub.iloc[i : i + 16]
                min_low = fwd["Low"].min()
                min_close = fwd["Close"].min()
                recovered = fwd["High"].max() >= prior_high

                if min_low >= row[col]:
                    surf_cnt += 1
                elif recovered and min_close >= (row[col] - 1.5 * row["ATR14"]):
                    undercut_recov_cnt += 1
                else:
                    fail_cnt += 1
                i += 8
            else:
                i += 1

        total_n = surf_cnt + undercut_recov_cnt + fail_cnt
        surf_pct = (surf_cnt / total_n * 100.0) if total_n > 0 else 0.0
        undercut_pct = (undercut_recov_cnt / total_n * 100.0) if total_n > 0 else 0.0
        fail_pct = (fail_cnt / total_n * 100.0) if total_n > 0 else 0.0

        cur_val = float(df[col].iloc[-1])
        cur_ang = float(df[ang_col].iloc[-1])
        single_state = classify_angle_regime(
            cur_ang if col == "EMA6" else 15.0,
            cur_ang if col == "EMA10" else 15.0,
            cur_ang if col == "EMA20" else 12.0,
            cur_ang if col == "SMA50" else 8.0,
        )

        ma_rows.append(
            [
                label,
                f"${cur_val:.2f}",
                f"{cur_ang:+.1f}°",
                single_state,
                f"{surf_pct:.0f}%",
                f"{undercut_pct:.0f}%",
                f"{fail_pct:.0f}%",
                total_n,
            ]
        )
        dna_stats[label] = {
            "surf_pct": surf_pct,
            "undercut_pct": undercut_pct,
            "fail_pct": fail_pct,
            "n": total_n,
        }

    # Swing-level Pullback Depth, Recovery Days, Squat Rate, and Peak 50-SMA Extension
    pb_depths_pct = []
    pb_depths_atr = []
    recov_days = []
    post_gains_pct = []
    peak_exts_atr = []
    squat_count = 0
    breakout_count = 0

    i = 50
    while i < len(sub) - 21:
        r = sub.iloc[i]
        if r["Close"] > r["SMA50"] and r["SMA50"] > r["SMA200"]:
            if r["Daily_Range"] <= 0.60 * r["ATR10"] and r["Volume"] <= 0.80 * r["V_SMA20"]:
                nxt = sub.iloc[i + 1]
                if nxt["High"] > r["High"]:
                    breakout_count += 1
                    if nxt["Close_Loc"] < 0.50 or sub.iloc[i + 2]["Low"] < nxt["Low"]:
                        squat_count += 1

            win_high = sub["High"].iloc[max(0, i - 15) : i + 1].max()
            if r["Low"] < sub["Low"].iloc[i - 1] and r["Close"] < win_high * 0.985:
                fwd = sub.iloc[i : i + 21]
                trough_idx = fwd["Low"].idxmin()
                trough_low = fwd.loc[trough_idx, "Low"]
                depth_pct = ((win_high - trough_low) / win_high) * 100.0
                depth_atr = (win_high - trough_low) / r["ATR14"]

                after_trough = sub.loc[trough_idx : min(len(sub) - 1, trough_idx + 20)]
                rec_bars = after_trough[after_trough["High"] >= win_high]
                if not rec_bars.empty:
                    first_rec_idx = rec_bars.index[0]
                    days_to_rec = int(first_rec_idx - trough_idx)
                    peak_after = after_trough["High"].max()
                    gain_pct = ((peak_after - trough_low) / trough_low) * 100.0
                    peak_ext = after_trough["Ext_50_ATR"].max()

                    pb_depths_pct.append(depth_pct)
                    pb_depths_atr.append(depth_atr)
                    recov_days.append(max(1, days_to_rec))
                    post_gains_pct.append(gain_pct)
                    peak_exts_atr.append(peak_ext)
                    i += 10
                    continue
        i += 1

    med_depth_pct = float(np.median(pb_depths_pct)) if pb_depths_pct else 3.5
    med_depth_atr = float(np.median(pb_depths_atr)) if pb_depths_atr else 1.1
    p75_depth_pct = float(np.percentile(pb_depths_pct, 75)) if pb_depths_pct else 5.5
    med_recov_days = float(np.median(recov_days)) if recov_days else 4.0
    squat_rate = (squat_count / breakout_count * 100.0) if breakout_count > 0 else 40.0
    med_swing_gain = float(np.median(post_gains_pct)) if post_gains_pct else 14.0
    med_peak_ext = float(np.median(peak_exts_atr)) if peak_exts_atr else 6.5

    u20 = dna_stats["20 EMA"]["undercut_pct"]
    u50 = dna_stats["50 SMA"]["undercut_pct"]
    s10 = dna_stats["10 EMA"]["surf_pct"]

    if s10 >= 55.0 and u20 < 35.0:
        dna_label = (
            f"Smooth 6/10-EMA Surfer ({s10:.0f}% hold >10E, "
            f"med depth -{med_depth_pct:.1f}%, {med_recov_days:.0f}d recov)"
        )
        is_shakeout_prone = False
    else:
        dna_label = (
            f"Shakeout-Prone ({u20:.0f}% undercut 20E [med -{med_depth_pct:.1f}%], "
            f"{u50:.0f}% hit 50S; {med_recov_days:.0f}d recov)"
        )
        is_shakeout_prone = True

    metric_rows = [
        [
            "Median Pullback Depth (%)",
            f"-{med_depth_pct:.1f}%",
            "Expected normal pullback from local swing high",
        ],
        [
            "Median Pullback Depth (ATR)",
            f"{med_depth_atr:.2f}x ATR",
            "Normal volatility breath during Stage-2 pauses",
        ],
        [
            "75th Percentile Pullback Depth (%)",
            f"-{p75_depth_pct:.1f}%",
            "Deep shakeout boundary before trend breaks",
        ],
        [
            "Median Recovery Duration (Days to New High)",
            f"{med_recov_days:.0f} trading days",
            "Fröhlich time-stop baseline if recovery stalls",
        ],
        [
            "Breakout 'Squat' Rate (% Stalling After Day 1)",
            f"{squat_rate:.0f}% (N={breakout_count})",
            "High >50% favors waiting for morning flush reclaim over chasing open",
        ],
        [
            "Median Post-Recovery Swing Gain (%)",
            f"+{med_swing_gain:.1f}%",
            "Typical upside leg once support reclaims",
        ],
        [
            "Median Peak 50-SMA Extension (ATR Multiple)",
            f"{med_peak_ext:.1f}x ATR",
            "Calibrates Clement Ang 7x–9x ATR partial trim targets",
        ],
    ]

    return {
        "ma_rows": ma_rows,
        "metric_rows": metric_rows,
        "dna_label": dna_label,
        "is_shakeout_prone": is_shakeout_prone,
        "squat_rate": squat_rate,
        "med_depth_pct": med_depth_pct,
        "med_recov_days": med_recov_days,
    }


# ==============================================================================
# 5. 5-MINUTE TACTICAL ENTRY & <2.0% STOP SIMULATOR (4 SEPARATE TRIGGERS)
# ==============================================================================
def analyze_5m_triggers(
    df_daily: pd.DataFrame, df_5m: pd.DataFrame, max_stop_pct: float = 0.02, is_shakeout_prone: bool = True
) -> dict:
    """Evaluates ORB, Intraday Flush Reclaim, 5m 6/20 EMA Cross, and 5m 6/20 MACD Cross."""
    pathway_names = [
        "1. Opening Range Break (1m / 5m ORB)",
        "2. Intraday Pullback / Handshake (AVWAP / EMA Reclaim)",
        "3. 5m 6/20 EMA Bullish Cross",
        "4. 5m 6/20 MACD Bullish Cross",
    ]
    stats = {name: {"n": 0, "wins_2r": 0, "net_r": [], "mfe_pct": []} for name in pathway_names}

    if df_5m.empty:
        empty_rows = [[n, 0, "N/A", "N/A", "N/A", "Insufficient 5m data"] for n in pathway_names]
        return {"rows": empty_rows, "game_plan": "No 5m data — use Daily AVWAP / 20 EMA Reclaim", "primary_trigger": "Daily AVWAP Reclaim"}

    grouped = list(df_5m.groupby(df_5m.index.date))
    for d_idx in range(1, len(grouped)):
        cur_date, day_bars = grouped[d_idx]
        prev_date, prev_bars = grouped[d_idx - 1]
        if len(day_bars) < 12 or len(prev_bars) < 12:
            continue

        prior_daily = df_daily[df_daily.index.date < cur_date]
        if prior_daily.empty:
            continue
        d_prev = prior_daily.iloc[-1]
        if not (d_prev["Close"] > d_prev["SMA50"]):
            continue

        prev_day_high = float(prev_bars["High"].max())
        prev_day_low = float(prev_bars["Low"].min())
        prev_day_mid = (prev_day_high + prev_day_low) / 2.0
        first_bar = day_bars.iloc[0]
        or_high = float(first_bar["High"])
        or_low = float(first_bar["Low"])

        def record_sim(pathway: str, entry_bar_pos: int, entry_px: float, raw_stop: float):
            stop_dist = (entry_px - raw_stop) / entry_px
            if stop_dist <= 0 or stop_dist > max_stop_pct:
                return
            risk = entry_px - raw_stop
            rem = day_bars.iloc[entry_bar_pos + 1 :]
            if rem.empty:
                return
            max_high = float(rem["High"].max())
            min_low = float(rem["Low"].min())
            close_px = float(rem["Close"].iloc[-1])

            mfe = ((max_high - entry_px) / entry_px) * 100.0
            hit_2r = max_high >= (entry_px + 2.0 * risk)
            stopped = min_low <= raw_stop

            if stopped and not hit_2r:
                r_out = -1.0
            elif hit_2r and not stopped:
                r_out = min(3.0, (max_high - entry_px) / risk)
            else:
                r_out = (close_px - entry_px) / risk

            stats[pathway]["n"] += 1
            if hit_2r and not stopped:
                stats[pathway]["wins_2r"] += 1
            stats[pathway]["net_r"].append(r_out)
            stats[pathway]["mfe_pct"].append(mfe)

        # Pathway 1: Opening Range Break
        if first_bar["Open"] >= prev_day_mid:
            for b in range(1, min(7, len(day_bars))):
                bar = day_bars.iloc[b]
                if bar["High"] > or_high:
                    entry = max(float(bar["Open"]), or_high + 0.01)
                    stop = max(or_low, entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[0], b, entry, stop)
                    break

        # Pathway 2: Intraday Pullback / Handshake
        morning_low = float(day_bars.iloc[:6]["Low"].min())
        if morning_low < float(first_bar["Open"]):
            for b in range(2, min(18, len(day_bars) - 1)):
                cur_b = day_bars.iloc[b]
                prv_b = day_bars.iloc[b - 1]
                nxt_b = day_bars.iloc[b + 1]
                if prv_b["Low"] <= morning_low * 1.003 and nxt_b["High"] > prv_b["High"]:
                    entry = max(float(nxt_b["Open"]), float(prv_b["High"]) + 0.01)
                    stop = max(morning_low, entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[1], b + 1, entry, stop)
                    break

        # Pathway 3: 5m 6/20 EMA Bullish Cross
        for b in range(2, min(24, len(day_bars) - 1)):
            cur_b = day_bars.iloc[b]
            prv_b = day_bars.iloc[b - 1]
            nxt_b = day_bars.iloc[b + 1]
            if prv_b["EMA6_5m"] <= prv_b["EMA20_5m"] and cur_b["EMA6_5m"] > cur_b["EMA20_5m"]:
                if nxt_b["High"] > cur_b["High"]:
                    entry = max(float(nxt_b["Open"]), float(cur_b["High"]) + 0.01)
                    swing_l = float(day_bars.iloc[max(0, b - 3) : b + 1]["Low"].min())
                    stop = max(swing_l, float(cur_b["Low"]), entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[2], b + 1, entry, stop)
                    break

        # Pathway 4: 5m 6/20 MACD Bullish Cross
        for b in range(2, min(24, len(day_bars) - 1)):
            cur_b = day_bars.iloc[b]
            prv_b = day_bars.iloc[b - 1]
            nxt_b = day_bars.iloc[b + 1]
            if prv_b["MACD_6_20"] <= prv_b["MACD_Sig"] and cur_b["MACD_6_20"] > cur_b["MACD_Sig"]:
                if nxt_b["High"] > cur_b["High"]:
                    entry = max(float(nxt_b["Open"]), float(cur_b["High"]) + 0.01)
                    swing_l = float(day_bars.iloc[max(0, b - 3) : b + 1]["Low"].min())
                    stop = max(swing_l, float(cur_b["Low"]), entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[3], b + 1, entry, stop)
                    break

    scored = []
    for name in pathway_names:
        s = stats[name]
        n = s["n"]
        if n > 0:
            wr = (s["wins_2r"] / n) * 100.0
            avg_r = float(np.mean(s["net_r"]))
            avg_mfe = float(np.mean(s["mfe_pct"]))
        else:
            wr, avg_r, avg_mfe = 0.0, -99.0, 0.0
        scored.append({"name": name, "n": n, "wr": wr, "avg_r": avg_r, "avg_mfe": avg_mfe})

    ranked = sorted(scored, key=lambda x: (x["n"] >= 2, x["avg_r"], x["wr"]), reverse=True)
    primary = ranked[0]["name"].split(". ", 1)[1]
    secondary = ranked[1]["name"].split(". ", 1)[1]

    rows = []
    for item in scored:
        if item["n"] == 0:
            verdict = "No valid <2.0% triggers in sample"
        elif item["name"] == ranked[0]["name"]:
            verdict = "PRIMARY TRIGGER (Highest Expectancy)"
        elif item["name"] == ranked[1]["name"]:
            verdict = "SECONDARY TRIGGER (Confirmed Alternative)"
        elif "ORB" in item["name"] and is_shakeout_prone:
            verdict = "AVOID 9:30 CHASE (Shakeout-Prone Daily DNA)"
        else:
            verdict = "Lower Expectancy — Use Only on A+ Confluence"

        rows.append(
            [
                item["name"],
                item["n"],
                f"{item['wr']:.0f}%" if item["n"] > 0 else "-",
                f"{item['avg_r']:+.2f}R" if item["n"] > 0 else "-",
                f"+{item['avg_mfe']:.1f}%" if item["n"] > 0 else "-",
                verdict,
            ]
        )

    orb_warning = " (Avoid 9:30 ORB)" if is_shakeout_prone and "ORB" not in primary else ""
    game_plan = f"Primary: {primary} | Secondary: {secondary}{orb_warning}"
    return {"rows": rows, "game_plan": game_plan, "primary_trigger": primary}


# ==============================================================================
# 6. TIERED <2.0% STOP LADDER & $60 RISK SIZING CALCULATOR
# ==============================================================================
def build_stop_and_sizing_ladder(
    df_daily: pd.DataFrame, df_5m: pd.DataFrame, params: dict
) -> dict:
    """Computes Tier 1 (LOD), Tier 2 (5m Swing Low), and Tier 3 (Prior 5m Candle Low)."""
    last_d = df_daily.iloc[-1]
    trigger_entry = round(float(last_d["High"]) + 0.05, 2)
    nlv = params["nlv"]
    pilot_risk_dollars = round(nlv * params["pilot_risk_pct"], 2)
    max_stop_pct = params["max_stop_pct"]

    lod_ref = round(float(last_d["Low"]), 2)
    if not df_5m.empty:
        last_session_date = df_5m.index.date[-1]
        last_day_5m = df_5m[df_5m.index.date == last_session_date]
        swing_low_5m = round(float(last_day_5m.iloc[-6:]["Low"].min()), 2)
        prior_candle_5m = round(float(last_day_5m.iloc[-2]["Low"]), 2)
    else:
        swing_low_5m = round(trigger_entry * 0.985, 2)
        prior_candle_5m = round(trigger_entry * 0.990, 2)

    tiers = [
        ("Tier 1: Low of Day (LOD)", f"Daily LOD (${lod_ref:.2f})", lod_ref),
        ("Tier 2: 5-Min Intraday Swing Low", f"5m Swing Low (${swing_low_5m:.2f})", swing_low_5m),
        ("Tier 3: Prior 5-Min Trigger Candle Low", f"Prior 5m Bar (${prior_candle_5m:.2f})", prior_candle_5m),
    ]

    ladder_rows = []
    recommended_tier = "Tier 3 (Capped at 2.0%)"
    rec_stop_pct = max_stop_pct * 100.0
    rec_shares = int(math.floor(pilot_risk_dollars / (trigger_entry * max_stop_pct)))
    rec_stop_px = round(trigger_entry * (1.0 - max_stop_pct), 2)
    found_valid = False

    for tier_name, ref_label, raw_stop in tiers:
        stop_px = raw_stop if raw_stop < trigger_entry else round(trigger_entry * 0.985, 2)
        dist_pct = ((trigger_entry - stop_px) / trigger_entry) * 100.0
        is_valid = dist_pct <= (max_stop_pct * 100.0)
        risk_per_sh = max(0.01, trigger_entry - stop_px)
        shares = int(math.floor(pilot_risk_dollars / risk_per_sh))
        pos_val = shares * trigger_entry
        pos_nlv_pct = (pos_val / nlv) * 100.0

        if is_valid and not found_valid:
            found_valid = True
            recommended_tier = tier_name
            rec_stop_pct = dist_pct
            rec_shares = shares
            rec_stop_px = stop_px

        ladder_rows.append(
            [
                tier_name,
                ref_label,
                f"${trigger_entry:.2f}",
                f"${stop_px:.2f}",
                f"{dist_pct:.2f}%",
                "YES (Use This)" if is_valid else "NO (>2.0% — Step Up)",
                f"${pilot_risk_dollars:.2f}",
                shares,
                f"${pos_val:,.0f} ({pos_nlv_pct:.1f}% NLV)",
            ]
        )

    sma50_now = float(last_d["SMA50"])
    atr14_now = float(last_d["ATR14"])
    ema21_now = float(last_d["EMA21"])
    ema10_now = float(last_d["EMA10"])
    trim_7x_px = sma50_now + (7.0 * atr14_now)
    trim_9x_px = sma50_now + (9.0 * atr14_now)
    addon_trigger_px = trigger_entry + 1.5 * (trigger_entry - rec_stop_px)
    addon_risk_dollars = round(nlv * params["addon_risk_pct"], 2)

    mgmt_rows = [
        [
            "Tranche 1 (Pilot Entry)",
            f"Buy {rec_shares} shs @ ${trigger_entry:.2f} | Hard Stop ${rec_stop_px:.2f} (-{rec_stop_pct:.2f}%) | Risk: ${pilot_risk_dollars:.2f} ({params['pilot_risk_pct']*100:.2f}% NLV)",
        ],
        [
            "Tranche 2 (Confirmed Add-On)",
            f"Unlock ONLY when price clears +1.5R (${addon_trigger_px:.2f}) & Tranche 1 stop moves to BE (${trigger_entry:.2f}); add with ${addon_risk_dollars:.2f} ({params['addon_risk_pct']*100:.2f}% NLV) risk on next 6/20 EMA higher-low",
        ],
        [
            "Trim Targets (7x & 9x ATR above 50-SMA)",
            f"Trim 20% at 7x ATR (${trim_7x_px:.2f}) & move stop to BE | Trim 20% at 9x ATR (${trim_9x_px:.2f})",
        ],
        [
            "Core Runner Guardrail",
            f"Exit remainder on daily close below 21 EMA (${ema21_now:.2f}); tighten to 10 EMA (${ema10_now:.2f}) after 7x ATR extension",
        ],
    ]

    pilot_summary = (
        f"{rec_shares} shs @ ${trigger_entry:.2f} "
        f"({recommended_tier.split(':')[0]} Stop: ${rec_stop_px:.2f} / -{rec_stop_pct:.2f}% | Add @ +1.5R BE)"
    )
    return {
        "ladder_rows": ladder_rows,
        "mgmt_rows": mgmt_rows,
        "pilot_summary": pilot_summary,
        "recommended_tier": recommended_tier,
        "rec_stop_pct": rec_stop_pct,
        "rec_shares": rec_shares,
    }


# ==============================================================================
# 7. MAIN EXECUTION & PAYLOAD DISPATCH
# ==============================================================================
def run_profile(cli_ticker: str = None, cli_source: str = None):
    ny_tz = pytz.timezone("America/New_York")
    now_str = datetime.datetime.now(ny_tz).strftime("%Y-%m-%d %H:%M ET")

    params = fetch_sheet_inputs(PERSONALITY_SHEET_ID)
    if cli_ticker:
        params["ticker"] = cli_ticker.strip().upper()
    if cli_source:
        params["source_5m"] = cli_source.strip().lower()

    ticker = params["ticker"]
    print(f"Generating Technical Pattern Profile for {ticker} ({now_str})...")

    df_daily = load_daily_data(ticker, years=params["lookback_years"])
    df_5m = load_5m_data(ticker, source=params["source_5m"])

    edges = evaluate_7_edges(ticker, df_daily)
    daily_dna = analyze_daily_personality(df_daily, lookback_years=params["lookback_years"])
    tactical_5m = analyze_5m_triggers(
        df_daily,
        df_5m,
        max_stop_pct=params["max_stop_pct"],
        is_shakeout_prone=daily_dna["is_shakeout_prone"],
    )
    sizing = build_stop_and_sizing_ladder(df_daily, df_5m, params)

    last = df_daily.iloc[-1]
    a6, a10, a20, a50 = (
        float(last["Ang_6E"]),
        float(last["Ang_10E"]),
        float(last["Ang_20E"]),
        float(last["Ang_50S"]),
    )
    angle_state = classify_angle_regime(a6, a10, a20, a50)
    raw_angles_str = f"6E: {a6:+.1f}° | 10E: {a10:+.1f}° | 20E: {a20:+.1f}° | 50S: {a50:+.1f}°"
    angle_scorecard_cell = f"{angle_state} ({raw_angles_str})"

    header_row = [
        "TECHNICAL PATTERN PROFILE — ON-DEMAND DOSSIER",
        f"Ticker: {ticker}",
        f"Updated (ET): {now_str}",
        f"Last Close: ${last['Close']:.2f}",
        f"20D ADR%: {last['ADR20_pct']:.2f}%",
        f"ATR(14): ${last['ATR14']:.2f}",
        f"50-SMA Ext: {last['Ext_50_ATR']:.2f}x ATR ({last['Ext_50_Pct']:+.1f}%)",
        f"Anchored VWAP ({last['AVWAP_Anchor_Date']}): ${last['AVWAP']:.2f}",
    ]

    scorecard_row = [
        edges["summary_str"],
        angle_scorecard_cell,
        daily_dna["dna_label"],
        tactical_5m["game_plan"],
        sizing["pilot_summary"],
    ]

    history_row = [
        now_str,
        ticker,
        round(float(last["Close"]), 2),
        f"{edges['edges_passed']}/7",
        angle_state,
        raw_angles_str,
        daily_dna["dna_label"],
        tactical_5m["primary_trigger"],
        sizing["recommended_tier"],
        f"{sizing['rec_stop_pct']:.2f}%",
        sizing["rec_shares"],
    ]

    payload = {
        "ticker": ticker,
        "timestamp_et": now_str,
        "header_row": header_row,
        "scorecard_row": scorecard_row,
        "ma_rows": daily_dna["ma_rows"],
        "metric_rows": daily_dna["metric_rows"],
        "trigger_5m_rows": tactical_5m["rows"],
        "ladder_rows": sizing["ladder_rows"],
        "mgmt_rows": sizing["mgmt_rows"],
        "history_row": history_row,
    }

    print("\n" + "=" * 88)
    print(" | ".join(header_row[1:]))
    print("=" * 88)
    print(f"EDGES ACTIVE : {scorecard_row[0]}")
    print(f"ANGLE REGIME : {scorecard_row[1]}")
    print(f"DAILY DNA    : {scorecard_row[2]}")
    print(f"5M GAME PLAN : {scorecard_row[3]}")
    print(f"PILOT SIZING : {scorecard_row[4]}")
    print("=" * 88)
    print("\n--- SECTION 1: DAILY MA ANGLES & UNDERCUT/RECOVERY MATRIX ---")
    print(
        pd.DataFrame(
            daily_dna["ma_rows"],
            columns=["MA", "Level", "Angle", "State", "Surf%", "Undercut+Recov%", "Fail%", "N"],
        ).to_string(index=False)
    )
    print("\n--- SECTION 2: 5-MINUTE ENTRY TRIGGER SCORECARD ---")
    print(
        pd.DataFrame(
            tactical_5m["rows"],
            columns=["5m Entry Pathway", "N", "Win->+2R", "Avg Net R", "Avg MFE", "Verdict"],
        ).to_string(index=False)
    )
    print("\n--- SECTION 3: TIERED <2.0% STOP LADDER & $60 RISK SIZING ---")
    print(
        pd.DataFrame(
            sizing["ladder_rows"],
            columns=["Tier", "Ref", "Entry", "Stop", "Dist%", "Valid?", "Risk$", "Shares", "Size"],
        ).to_string(index=False)
    )

    if PERSONALITY_WEBHOOK_URL and "http" in PERSONALITY_WEBHOOK_URL:
        res = requests.post(PERSONALITY_WEBHOOK_URL, json=payload, timeout=25)
        print(f"\nPushed dossier to Google Sheet: {res.text}")
    else:
        with open("latest_ticker_profile.json", "w") as f:
            json.dump(payload, f, indent=2)
        print("\nSaved local output to latest_ticker_profile.json (Webhook URL not yet set).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="On-Demand Technical Pattern Profile Engine")
    parser.add_argument("--ticker", type=str, default=None, help="Override ticker symbol (e.g. NVDA)")
    parser.add_argument("--source", type=str, default=None, choices=["yfinance", "ibkr"], help="5m data source")
    args = parser.parse_args()
    run_profile(cli_ticker=args.ticker, cli_source=args.source)
