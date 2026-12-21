import argparse
import datetime
import io
import json
import math
import os
import re
import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf

# ==============================================================================
# 1. CONFIGURATION (Pre-configured Sheet ID; set your Apps Script Web App URL)
# ==============================================================================
PERSONALITY_SHEET_ID = os.environ.get(
    "PERSONALITY_SHEET_ID", "1exvpMb_y2uV40lELw8EwsKX2SUPhKtqynXnt-kIoQ78"
)
PERSONALITY_WEBHOOK_URL = os.environ.get(
    "PERSONALITY_WEBHOOK_URL", "YOUR_APPS_SCRIPT_WEBHOOK_URL"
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

# Fixed Stop (%) reference presets matching Profile_Output!D46:D53 (8 descending rows)
DEFAULT_FIXED_STOP_PCTS = [0.025, 0.02, 0.0175, 0.015, 0.0125, 0.01, 0.0075, 0.005]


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
    """Parses percentage strings like '0.20%' -> 0.002 or decimals like '0.002' -> 0.002."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    num = _clean_num(s, default)
    if "%" in s or num >= 0.25:
        return num / 100.0
    return num


def _parse_ticker_input_csv(csv_text: str, defaults: dict) -> dict:
    """Parses Ticker_Input A1:B18 key-value rows into 4-tier control panel parameters."""
    df = pd.read_csv(io.StringIO(csv_text), header=None)
    kv = {}
    for _, row in df.iterrows():
        k = str(row.iloc[0]).strip().lower()
        v = row.iloc[1] if len(row) > 1 else None
        if k and k != "nan":
            kv[k] = v

    def lookup(*prefixes: str, exclude: tuple = ()):
        for prefix in prefixes:
            for k, v in kv.items():
                if k.startswith(prefix) and not any(ex in k for ex in exclude):
                    return v
        return None

    out = dict(defaults)

    t_val = lookup("target ticker")
    if t_val is not None and str(t_val).strip().upper() not in ("", "NAN"):
        out["ticker"] = str(t_val).strip().upper()

    out["nlv"] = _clean_num(lookup("account nlv"), out["nlv"])

    # Option C 4-Tier Pilot Risk Inputs (D / C / B / A; excludes paired add-on rows)
    legacy_pilot = lookup("pilot risk (%")
    pilot_excl = ("paired", "add-on", "addon")
    out["tier_d_pct"] = _parse_pct(
        lookup("tier d — micro", "tier d - micro", "tier d", exclude=pilot_excl), out["tier_d_pct"]
    )
    out["tier_c_pct"] = _parse_pct(
        lookup("tier c — probe", "tier c - probe", "tier c", exclude=pilot_excl), out["tier_c_pct"]
    )
    out["tier_b_pct"] = _parse_pct(
        lookup("tier b — standard", "tier b - standard", "tier b", exclude=pilot_excl), out["tier_b_pct"]
    )
    out["tier_a_pct"] = _parse_pct(
        lookup("tier a — full", "tier a - full", "tier a", exclude=pilot_excl),
        _parse_pct(legacy_pilot, out["tier_a_pct"]) if legacy_pilot is not None else out["tier_a_pct"],
    )

    # Option C 4-Tier Paired Add-On Risk Inputs (D / C / B / A)
    legacy_addon = lookup("add-on risk")
    out["addon_d_pct"] = _parse_pct(
        lookup("tier d — paired", "tier d - paired"), out["addon_d_pct"]
    )
    out["addon_c_pct"] = _parse_pct(
        lookup("tier c — paired", "tier c - paired"), out["addon_c_pct"]
    )
    out["addon_b_pct"] = _parse_pct(
        lookup("tier b — paired", "tier b - paired"), out["addon_b_pct"]
    )
    out["addon_a_pct"] = _parse_pct(
        lookup("tier a — paired", "tier a - paired"),
        _parse_pct(legacy_addon, out["addon_a_pct"]) if legacy_addon is not None else out["addon_a_pct"],
    )

    active_tier_val = lookup("active / default tier", "active tier")
    if active_tier_val is not None and str(active_tier_val).strip().lower() not in ("", "nan"):
        out["active_tier_mode"] = str(active_tier_val).strip()

    out["max_stop_pct"] = _parse_pct(lookup("max stop cap"), out["max_stop_pct"])
    out["heat_cap_pct"] = _parse_pct(lookup("total pilot heat cap", "heat cap"), out["heat_cap_pct"])
    out["lookback_years"] = int(_clean_num(lookup("daily lookback"), out["lookback_years"]))

    src_val = lookup("5-min data source")
    if src_val is not None:
        out["source_5m"] = "ibkr" if "ibkr" in str(src_val).lower() else "yfinance"

    return out


def fetch_sheet_inputs(sheet_id: str) -> dict:
    """Reads control panel parameters directly from Ticker_Input tab via CSV export."""
    defaults = {
        "ticker": "NVDA",
        "nlv": 10000.0,
        "tier_d_pct": 0.002,
        "tier_c_pct": 0.003,
        "tier_b_pct": 0.004,
        "tier_a_pct": 0.006,
        "addon_d_pct": 0.003,
        "addon_c_pct": 0.004,
        "addon_b_pct": 0.006,
        "addon_a_pct": 0.008,
        "active_tier_mode": "Auto",
        "max_stop_pct": 0.02,
        "heat_cap_pct": 0.012,
        "lookback_years": 3,
        "source_5m": "yfinance",
    }
    if not sheet_id or "YOUR_" in sheet_id:
        print("Notice: PERSONALITY_SHEET_ID not set; using default ticker.")
        return defaults

    if "/d/" in sheet_id:
        sheet_id = sheet_id.split("/d/")[1].split("/")[0]

    candidate_urls = [
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid=0",
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet=Ticker_Input",
    ]
    last_exc = None
    for url in candidate_urls:
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            if "target ticker" in resp.text.lower():
                parsed = _parse_ticker_input_csv(resp.text, defaults)
                print(
                    f"Loaded Ticker_Input from Sheet -> Ticker: {parsed['ticker']} | "
                    f"NLV: ${parsed['nlv']:,.0f} | "
                    f"Tiers D/C/B/A: {parsed['tier_d_pct']*100:.2f}% / {parsed['tier_c_pct']*100:.2f}% / "
                    f"{parsed['tier_b_pct']*100:.2f}% / {parsed['tier_a_pct']*100:.2f}% | "
                    f"Mode: {parsed['active_tier_mode']} | Heat Cap: {parsed['heat_cap_pct']*100:.2f}%"
                )
                return parsed
        except Exception as exc:
            last_exc = exc

    print(f"Warning: Could not read Ticker_Input from Sheet ({last_exc}). Using defaults.")
    return defaults


def clean_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    """Flattens MultiIndex columns from yfinance if present and drops NaN rows."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return out


def compute_avwap_from(df: pd.DataFrame, anchor_idx) -> float:
    """Computes Anchored VWAP (HLC3 volume-weighted) from anchor_idx to the latest bar."""
    sl = df.loc[anchor_idx:]
    if sl.empty or sl["Volume"].sum() <= 0:
        return float(df["Close"].iloc[-1])
    tp = (sl["High"] + sl["Low"] + sl["Close"]) / 3.0
    return float((tp * sl["Volume"]).sum() / sl["Volume"].sum())


def load_daily_data(ticker: str, years: int = 3) -> pd.DataFrame:
    """Downloads multi-year daily OHLCV bars and computes MAs, angles, VCP, pocket pivots & 3 AVWAPs."""
    period_str = f"{max(3, years + 1)}y"
    raw = yf.download(ticker, period=period_str, interval="1d", auto_adjust=True, progress=False)
    df = clean_yf_df(raw)
    if len(df) < 60:
        raise ValueError(f"Insufficient daily history for {ticker} ({len(df)} bars).")

    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    # Moving Averages (6/10/20/21 EMA + 50/150/200 SMA)
    df["EMA6"] = c.ewm(span=6, adjust=False).mean()
    df["EMA10"] = c.ewm(span=10, adjust=False).mean()
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA21"] = c.ewm(span=21, adjust=False).mean()
    df["SMA50"] = c.rolling(50).mean()
    df["SMA150"] = c.rolling(150).mean()
    df["SMA200"] = c.rolling(200).mean()

    # True Range, ATR(10), ATR(14), ATR(50), 20D ADR%
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    df["ATR10"] = tr.rolling(10).mean()
    df["ATR14"] = tr.rolling(14).mean()
    df["ATR50"] = tr.rolling(50).mean()
    df["ADR20_pct"] = ((h / l).rolling(20).mean() - 1.0) * 100.0

    # Volume, Gaps & Candle Metrics
    df["V_SMA20"] = v.rolling(20).mean()
    df["DDV20"] = (c * v).rolling(20).mean()
    df["Daily_Range"] = h - l
    df["Close_Loc"] = (c - l) / df["Daily_Range"].replace(0, np.nan)
    df["Pct_Chg"] = c.pct_change()
    df["Gap_Pct"] = (o - c.shift(1)) / c.shift(1)

    # Scale-Invariant ATR-Normalized MA Angles (Matches KID v6.9 exactly)
    df["Ang_6E"] = np.degrees(np.arctan((df["EMA6"] - df["EMA6"].shift(5)) / (5.0 * df["ATR14"])))
    df["Ang_10E"] = np.degrees(np.arctan((df["EMA10"] - df["EMA10"].shift(5)) / (5.0 * df["ATR14"])))
    df["Ang_20E"] = np.degrees(np.arctan((df["EMA20"] - df["EMA20"].shift(5)) / (5.0 * df["ATR14"])))
    df["Ang_50S"] = np.degrees(np.arctan((df["SMA50"] - df["SMA50"].shift(10)) / (10.0 * df["ATR14"])))
    df["Ang_200S"] = np.degrees(np.arctan((df["SMA200"] - df["SMA200"].shift(20)) / (20.0 * df["ATR14"])))

    # 50-SMA Extension & 52-Week High Distance
    df["Ext_50_ATR"] = (c - df["SMA50"]) / df["ATR14"]
    df["Ext_50_Pct"] = ((c - df["SMA50"]) / df["SMA50"]) * 100.0
    high_52w = float(h.iloc[-min(252, len(df)) :].max())
    df["Pct_Below_52W"] = ((high_52w - c) / high_52w) * 100.0

    # Pocket Pivots (5-day and 10-day: up-day volume > max down-day volume in prior 5 or 10 bars)
    down_vol = v.where(c < c.shift(1), 0.0)
    max_dn_5 = down_vol.shift(1).rolling(5).max()
    max_dn_10 = down_vol.shift(1).rolling(10).max()
    df["PP_5D"] = (c > c.shift(1)) & (v > max_dn_5) & (max_dn_5 > 0)
    df["PP_10D"] = (c > c.shift(1)) & (v > max_dn_10) & (max_dn_10 > 0)

    # Martin Luk's 3 Institutional Anchored VWAPs (Catalyst/EP Day, Recent Swing High, Pivot Low)
    recent = df.iloc[-65:].copy()
    vol_ratio = recent["Volume"] / recent["V_SMA20"].replace(0, np.nan)
    cat_candidates = recent[(vol_ratio >= 2.0) & (recent["Pct_Chg"] >= 0.03)]
    cat_idx = cat_candidates.index[-1] if not cat_candidates.empty else recent.index[0]
    high_idx = recent["High"].idxmax()
    low_idx = recent["Low"].idxmin()

    df.attrs["avwap_cat"] = compute_avwap_from(df, cat_idx)
    df.attrs["avwap_cat_date"] = cat_idx.strftime("%m/%d")
    df.attrs["avwap_high"] = compute_avwap_from(df, high_idx)
    df.attrs["avwap_high_date"] = high_idx.strftime("%m/%d")
    df.attrs["avwap_low"] = compute_avwap_from(df, low_idx)
    df.attrs["avwap_low_date"] = low_idx.strftime("%m/%d")

    return df


def load_5m_data(ticker: str, source: str = "yfinance") -> pd.DataFrame:
    """Loads 5-minute intraday bars (60d via yfinance, or 1y via local IBKR TWS/Gateway)."""
    df5 = pd.DataFrame()
    if source == "ibkr":
        try:
            from ib_insync import IB, Stock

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
        except Exception as exc:
            print(f"IBKR fallback to yfinance 60d ({exc})")
            df5 = pd.DataFrame()

    if df5.empty:
        raw5 = yf.download(ticker, period="60d", interval="5m", auto_adjust=True, progress=False)
        df5 = clean_yf_df(raw5)
        if df5.empty:
            return df5

        if df5.index.tz is None:
            df5.index = df5.index.tz_localize("UTC").tz_convert("America/New_York")
        else:
            df5.index = df5.index.tz_convert("America/New_York")
        df5 = df5.between_time("09:30", "15:55").copy()

    c5 = df5["Close"]
    df5["EMA6_5m"] = c5.ewm(span=6, adjust=False).mean()
    df5["EMA20_5m"] = c5.ewm(span=20, adjust=False).mean()
    df5["MACD_6_20"] = df5["EMA6_5m"] - df5["EMA20_5m"]
    df5["MACD_Sig"] = df5["MACD_6_20"].ewm(span=9, adjust=False).mean()
    return df5


# ==============================================================================
# 3. 7-EDGE EVALUATOR, KID WEIGHTED ALPHA & RS-DIVERGENCE CLASSIFIER
# ==============================================================================
def _kid_weighted_mom(series: pd.Series) -> float:
    """Exact KID v6.9 weighted momentum (40% 3M, 20% 6M, 20% 9M, 20% 12M)."""
    n = len(series)
    c0 = float(series.iloc[-1])
    p63 = c0 / float(series.iloc[-min(n, 63)])
    p126 = c0 / float(series.iloc[-min(n, 126)])
    p189 = c0 / float(series.iloc[-min(n, 189)])
    p252 = c0 / float(series.iloc[-min(n, 252)])
    return 0.4 * p63 + 0.2 * p126 + 0.2 * p189 + 0.2 * p252


def evaluate_7_edges(ticker: str, df: pd.DataFrame) -> dict:
    """Evaluates 7 edges, KID Alpha Ratios (SPY/QQQ), and RS-Divergence Base Posture."""
    benchmarks = ["SPY", "QQQ"] + list(SECTOR_ETFS.values())
    b_raw = yf.download(benchmarks, period="1y", interval="1d", auto_adjust=True, progress=False)["Close"]
    b_raw = b_raw.dropna(how="all")

    # Edge 1: Index Trend Health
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

    qqq_s = b_raw["QQQ"].dropna()
    spy_s = b_raw["SPY"].dropna()

    # Edge 2 & 3: Neutral Breadth & Uncrowded Positioning Proxy
    qqq_ext = (qqq_s.iloc[-1] / qqq_s.rolling(50).mean().iloc[-1]) - 1.0
    breadth_neutral = -0.04 <= qqq_ext <= 0.08
    positioning_clean = qqq_ext < 0.09

    # Edge 4 & 5: Relative Strength vs QQQ & SPY (1M) + Exact KID Weighted Alpha Ratios
    t_ret_21 = (df["Close"].iloc[-1] / df["Close"].iloc[-22]) - 1.0
    qqq_ret_21 = (qqq_s.iloc[-1] / qqq_s.iloc[-22]) - 1.0
    spy_ret_21 = (spy_s.iloc[-1] / spy_s.iloc[-22]) - 1.0
    rs_qqq_ok = t_ret_21 > qqq_ret_21
    rs_spy_ok = t_ret_21 > spy_ret_21

    stock_wm = _kid_weighted_mom(df["Close"])
    alpha_spy = stock_wm / max(0.01, _kid_weighted_mom(spy_s))
    alpha_qqq = stock_wm / max(0.01, _kid_weighted_mom(qqq_s))

    # Daily Posture vs QQQ (RS-Divergent Base Leader vs Lockstep Group Reclaim vs Lagging)
    t_low_first = float(df["Low"].iloc[-25:-12].min())
    t_low_recent = float(df["Low"].iloc[-12:].min())
    q_low_first = float(qqq_s.iloc[-25:-12].min())
    q_low_recent = float(qqq_s.iloc[-12:].min())
    above_50_or_200 = (df["Close"].iloc[-1] > df["SMA50"].iloc[-1]) or (
        df["Close"].iloc[-1] > df["SMA200"].iloc[-1]
    )

    if t_low_recent > t_low_first and q_low_recent <= q_low_first and alpha_qqq >= 1.15:
        posture_label = "RS-Divergent Base Leader (Higher Lows vs. QQQ)"
    elif above_50_or_200 and (rs_qqq_ok or alpha_qqq >= 1.10):
        posture_label = "Lockstep / Group-Move Leader (Holding Key MAs)"
    else:
        posture_label = "Lagging / Overhead Supply (No RS Edge Yet)"

    # Edge 6: Leading Group / Sector ETF Check
    etf_scores = []
    for label, etf in SECTOR_ETFS.items():
        if etf not in b_raw.columns:
            continue
        es = b_raw[etf].dropna()
        if len(es) < 65:
            continue
        r21 = (es.iloc[-1] / es.iloc[-22]) - 1.0
        above_50 = es.iloc[-1] > es.rolling(50).mean().iloc[-1]
        corr = df["Close"].pct_change().iloc[-63:].corr(es.pct_change().iloc[-63:])
        etf_scores.append(
            {
                "etf": etf,
                "r21": r21,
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

    # Edge 7: Tight Coil / VCP Setup Presence
    last = df.iloc[-1]
    prev = df.iloc[-2]
    is_tight_bar = (last["Daily_Range"] <= 0.65 * last["ATR10"]) or (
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
        "index_healthy": index_healthy,
        "summary_str": summary_str,
        "alpha_spy": alpha_spy,
        "alpha_qqq": alpha_qqq,
        "posture_label": posture_label,
        "matched_etf": best_match["etf"],
        "match_rank": match_rank,
    }


# ==============================================================================
# 4. DAILY "TICKER PERSONALITY" PROFILER (200-SMA + 12 PLAIN-ENGLISH METRICS)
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


def determine_auto_tier(edges: dict, angle_state: str, params: dict) -> dict:
    """Mirrors Profile_Output!F54 4-tier Auto-Tier recommendation rules verbatim."""
    mode = str(params.get("active_tier_mode", "Auto")).strip()
    td = params["tier_d_pct"]
    tc = params["tier_c_pct"]
    tb = params["tier_b_pct"]
    ta = params["tier_a_pct"]

    if mode and mode.lower() != "auto":
        req_pct = _parse_pct(mode, tb)
        options = [
            ("Tier D", td, params["addon_d_pct"]),
            ("Tier C", tc, params["addon_c_pct"]),
            ("Tier B", tb, params["addon_b_pct"]),
            ("Tier A", ta, params["addon_a_pct"]),
        ]
        chosen = min(options, key=lambda x: abs(x[1] - req_pct))
        return {
            "code": chosen[0],
            "pct": req_pct,
            "addon_pct": chosen[2],
            "label": f"{req_pct*100:.2f}% (Manual)",
            "short_pct": f"{req_pct*100:.2f}%",
        }

    x = edges["edges_passed"]
    idx_ok = bool(edges.get("index_healthy", False))
    top_group = int(edges.get("match_rank", 99)) <= 4
    not_declining = "Declining" not in angle_state
    coiled_or_sweet = ("Coiled Launchpad" in angle_state) or ("Sweet-Spot" in angle_state)
    transitional_ok = "Transitional" in angle_state

    if x >= 6 and not_declining and idx_ok and coiled_or_sweet:
        return {
            "code": "Tier A",
            "pct": ta,
            "addon_pct": params["addon_a_pct"],
            "label": f"{ta*100:.2f}% (Tier A — Full)",
            "short_pct": f"{ta*100:.2f}%",
        }
    if x >= 5 and (top_group or transitional_ok or coiled_or_sweet):
        return {
            "code": "Tier B",
            "pct": tb,
            "addon_pct": params["addon_b_pct"],
            "label": f"{tb*100:.2f}% (Tier B — Standard)",
            "short_pct": f"{tb*100:.2f}%",
        }
    if x >= 4:
        return {
            "code": "Tier C",
            "pct": tc,
            "addon_pct": params["addon_c_pct"],
            "label": f"{tc*100:.2f}% (Tier C — Probe)",
            "short_pct": f"{tc*100:.2f}%",
        }
    return {
        "code": "Tier D",
        "pct": td,
        "addon_pct": params["addon_d_pct"],
        "label": f"{td*100:.2f}% (Tier D — Micro)",
        "short_pct": f"{td*100:.2f}%",
    }


def analyze_daily_personality(df: pd.DataFrame, lookback_years: int, edges: dict) -> dict:
    """Profiles 6E/10E/20E/50S/200S behavior, support confluence, and 12 daily DNA metrics."""
    bars = min(len(df) - 1, lookback_years * 252)
    sub_dates = df.iloc[-bars:].index
    sub = df.iloc[-bars:].copy().reset_index(drop=True)

    ma_configs = [
        ("6 EMA", "EMA6", "Ang_6E"),
        ("10 EMA", "EMA10", "Ang_10E"),
        ("20 EMA", "EMA20", "Ang_20E"),
        ("50 SMA", "SMA50", "Ang_50S"),
        ("200 SMA", "SMA200", "Ang_200S"),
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
            if pd.isna(row[col]):
                i += 1
                continue
            if col == "SMA200":
                valid_ctx = row["SMA200"] >= sub["SMA200"].iloc[max(0, i - 10)] * 0.995
            else:
                valid_ctx = row["Close"] > row["SMA50"] and row["SMA50"] > row["SMA200"]

            if not valid_ctx:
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
        cur_ang = float(df[ang_col].iloc[-1]) if not pd.isna(df[ang_col].iloc[-1]) else 0.0
        single_state = classify_angle_regime(
            cur_ang if col == "EMA6" else 15.0,
            cur_ang if col == "EMA10" else 15.0,
            cur_ang if col == "EMA20" else 12.0,
            cur_ang if col in ("SMA50", "SMA200") else 8.0,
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

    # Multi-Layer Support Confluence Zone Detector (MAs + 3 Anchored VWAPs within 1.5%)
    last = df.iloc[-1]
    close_now = float(last["Close"])
    guardrails = [
        ("6 EMA", float(last["EMA6"])),
        ("10 EMA", float(last["EMA10"])),
        ("20 EMA", float(last["EMA20"])),
        ("50 SMA", float(last["SMA50"])),
        ("200 SMA", float(last["SMA200"])),
        (f"Cat AVWAP ({df.attrs['avwap_cat_date']})", df.attrs["avwap_cat"]),
        (f"High AVWAP ({df.attrs['avwap_high_date']})", df.attrs["avwap_high"]),
        (f"Low AVWAP ({df.attrs['avwap_low_date']})", df.attrs["avwap_low"]),
    ]
    guardrails = [(n, p) for n, p in guardrails if not np.isnan(p) and p > 0]
    clusters = []
    for idx_g, (name_a, px_a) in enumerate(guardrails):
        members = [f"{name_a} (${px_a:.2f})"]
        for name_b, px_b in guardrails[idx_g + 1 :]:
            if abs(px_a - px_b) / px_a <= 0.015:
                members.append(f"{name_b} (${px_b:.2f})")
        if len(members) >= 2:
            dist_from_close = ((px_a - close_now) / close_now) * 100.0
            clusters.append((abs(dist_from_close), f"{' + '.join(members)} [{dist_from_close:+.1f}% vs Close]"))

    if clusters:
        clusters.sort(key=lambda x: x[0])
        confluence_str = "ACTIVE CONFLUENCE: " + " | ".join([c[1] for c in clusters[:2]])
    else:
        confluence_str = "No tight MA/AVWAP cluster within 1.5% — watch individual daily MAs above."

    # Swing-level Pullback Depth, Recovery Days, Squat Rate, Peak Extension & Trailing MA Backtest
    pb_depths_pct = []
    pb_depths_atr = []
    recov_days = []
    post_gains_pct = []
    peak_exts_atr = []
    pb_episodes = []
    trail_r = {"10 EMA": [], "21 EMA": [], "50 SMA": []}
    squat_count = 0
    breakout_count = 0
    gap_gt_2pct_days = 0
    stage2_days = 0

    i = 50
    while i < len(sub) - 25:
        r = sub.iloc[i]
        if r["Close"] > r["SMA50"] and r["SMA50"] > r["SMA200"]:
            stage2_days += 1
            if r["Gap_Pct"] <= -0.02:
                gap_gt_2pct_days += 1

            if r["Daily_Range"] <= 0.65 * r["ATR10"] and r["Volume"] <= 0.80 * r["V_SMA20"]:
                nxt = sub.iloc[i + 1]
                if nxt["High"] > r["High"]:
                    breakout_count += 1
                    if nxt["Close_Loc"] < 0.50 or sub.iloc[i + 2]["Low"] < nxt["Low"]:
                        squat_count += 1

            win_slice = sub["High"].iloc[max(0, i - 15) : i + 1]
            win_high_idx = win_slice.idxmax()
            win_high = float(win_slice.loc[win_high_idx])
            if r["Low"] < sub["Low"].iloc[i - 1] and r["Close"] < win_high * 0.985:
                fwd = sub.iloc[i : i + 21]
                trough_idx = fwd["Low"].idxmin()
                trough_low = float(fwd.loc[trough_idx, "Low"])
                depth_pct = ((win_high - trough_low) / win_high) * 100.0
                depth_atr = (win_high - trough_low) / r["ATR14"]

                after_trough = sub.loc[trough_idx : min(len(sub) - 1, trough_idx + 40)]
                rec_bars = after_trough[after_trough["High"] >= win_high]
                if not rec_bars.empty:
                    first_rec_idx = rec_bars.index[0]
                    days_to_rec = int(first_rec_idx - trough_idx)
                    peak_after = float(after_trough["High"].max())
                    gain_pct = ((peak_after - trough_low) / trough_low) * 100.0
                    peak_ext = float(after_trough["Ext_50_ATR"].max())

                    pb_depths_pct.append(depth_pct)
                    pb_depths_atr.append(depth_atr)
                    recov_days.append(max(1, days_to_rec))
                    post_gains_pct.append(gain_pct)
                    peak_exts_atr.append(peak_ext)
                    pb_episodes.append(
                        {
                            "peak_date": sub_dates[win_high_idx].strftime("%Y-%m-%d"),
                            "peak_px": win_high,
                            "trough_date": sub_dates[trough_idx].strftime("%Y-%m-%d"),
                            "trough_px": trough_low,
                            "depth_pct": float(depth_pct),
                            "depth_atr": float(depth_atr),
                            "gain_pct": float(gain_pct),
                        }
                    )

                    entry_sim = float(win_high)
                    risk_sim = max(entry_sim * 0.015, 0.01)
                    run_slice = sub.loc[first_rec_idx : min(len(sub) - 1, first_rec_idx + 45)]
                    for ma_name, ma_col in [("10 EMA", "EMA10"), ("21 EMA", "EMA21"), ("50 SMA", "SMA50")]:
                        exits = run_slice[run_slice["Close"] < run_slice[ma_col]]
                        exit_px = float(exits.iloc[0]["Close"]) if not exits.empty else float(run_slice.iloc[-1]["Close"])
                        trail_r[ma_name].append((exit_px - entry_sim) / risk_sim)

                    i += 10
                    continue
        i += 1

    med_depth_pct = float(np.median(pb_depths_pct)) if pb_depths_pct else 6.5
    med_depth_atr = float(np.median(pb_depths_atr)) if pb_depths_atr else 1.5
    p75_depth_pct = float(np.percentile(pb_depths_pct, 75)) if pb_depths_pct else 9.5
    med_recov_days = float(np.median(recov_days)) if recov_days else 5.0
    squat_rate = (squat_count / breakout_count * 100.0) if breakout_count > 0 else 45.0
    med_swing_gain = float(np.median(post_gains_pct)) if post_gains_pct else 16.0
    med_peak_ext = float(np.median(peak_exts_atr)) if peak_exts_atr else 6.0
    overnight_gap_risk_pct = (gap_gt_2pct_days / stage2_days * 100.0) if stage2_days > 0 else 3.0

    trail_avgs = {k: (float(np.mean(v)) if v else 0.0) for k, v in trail_r.items()}
    best_trail_ma = max(trail_avgs, key=trail_avgs.get)
    best_trail_r = trail_avgs[best_trail_ma]

    base_win = df.iloc[-60:]
    base_high_idx = base_win["High"].idxmax()
    base_high_px = float(base_win.loc[base_high_idx, "High"])
    after_base_high = df.loc[base_high_idx:]
    base_bars = max(1, len(after_base_high) - 1)
    base_low_px = float(after_base_high["Low"].min())
    base_depth_pct = ((base_high_px - base_low_px) / base_high_px) * 100.0

    atr_ratio = float(last["ATR10"] / last["ATR50"]) if last["ATR50"] > 0 else 1.0
    spread_3d_pct = ((df["High"].iloc[-3:].max() - df["Low"].iloc[-3:].min()) / close_now) * 100.0

    pp5_cnt = int(df["PP_5D"].iloc[-15:].sum())
    pp10_cnt = int(df["PP_10D"].iloc[-15:].sum())
    vdu_ratio = float(last["Volume"] / last["V_SMA20"]) if last["V_SMA20"] > 0 else 1.0

    last_20 = df.iloc[-20:]
    up_vol = float(last_20.loc[last_20["Close"] >= last_20["Close"].shift(1), "Volume"].sum())
    dn_vol = float(last_20.loc[last_20["Close"] < last_20["Close"].shift(1), "Volume"].sum())
    ud_vol_ratio = up_vol / max(1.0, dn_vol)

    squat_action = (
        f"High >50% ({squat_rate:.0f}%) — Avoid chasing 9:30 AM ORB; wait for intraday flush reclaim or 6/20 cross."
        if squat_rate >= 50.0
        else f"Low <50% ({squat_rate:.0f}%) — Early 1m/5m ORB breakouts follow through cleanly when tight."
    )
    ext_action = (
        f"Peaks at {med_peak_ext:.1f}x ATR (<7x) — Trim 20-30% partials early near {max(2.5, med_peak_ext - 0.5):.1f}x-{med_peak_ext:.1f}x ATR instead of waiting for 7x."
        if med_peak_ext < 6.0
        else f"Capable of {med_peak_ext:.1f}x ATR runs — Scale 20% at 7x ATR (lock BE) and 20% at 9x ATR per Clement Ang."
    )
    base_action = (
        f"Tight <=20% base ({base_bars}d, -{base_depth_pct:.1f}%) — Constructive structure; stalk pivot or MA pullback entry."
        if base_depth_pct <= 20.0
        else f"Wide >20% base (-{base_depth_pct:.1f}%) — Require right-side tightening before risking pilot capital."
    )
    vcp_action = (
        f"Coiling (ATR10/50={atr_ratio:.2f}, 3D={spread_3d_pct:.1f}%) — Tight stop <2.0% is available; set buy-stop alerts."
        if atr_ratio <= 0.85
        else f"Expanded range (ATR10/50={atr_ratio:.2f}) — Wait for 2-3 inside/tight days so LOD stop fits <=2.0%."
    )
    pp_action = (
        f"Active accumulation ({pp10_cnt}x 10D PP, VDU={vdu_ratio:.2f}x) — Institutional footprint confirmed; buy next MA/AVWAP test."
        if (pp10_cnt >= 1 or pp5_cnt >= 2)
        else f"Quiet volume (VDU={vdu_ratio:.2f}x) — Wait for a high-volume Pocket Pivot or opening thrust before entering."
    )

    recent_eps = pb_episodes[-4:][::-1]  # newest first
    if recent_eps:
        ep_pct_str = " | Recent: " + " ; ".join(
            [
                f"{e['peak_date']} (${e['peak_px']:.2f}) -> {e['trough_date']} (${e['trough_px']:.2f}): -{e['depth_pct']:.1f}%"
                for e in recent_eps
            ]
        )
        ep_atr_str = " | Recent: " + " ; ".join(
            [
                f"{e['peak_date']} -> {e['trough_date']}: {e['depth_atr']:.2f}x ATR"
                for e in recent_eps
            ]
        )
        ep_gain_str = " | Recent: " + " ; ".join(
            [
                f"{e['trough_date']} (${e['trough_px']:.2f}): +{e['gain_pct']:.1f}%"
                for e in recent_eps
            ]
        )
    else:
        ep_pct_str = ep_atr_str = ep_gain_str = ""

    metric_rows = [
        [
            "1. Median Pullback Depth (%)",
            f"-{med_depth_pct:.1f}%",
            f"Half of all healthy uptrend pullbacks in this stock dip at least {med_depth_pct:.1f}% off their swing high before turning up.{ep_pct_str}",
            f"Do not buy tiny 1-2% dips; let a normal ~{med_depth_pct:.0f}% pullback complete before entering.",
        ],
        [
            "2. Median Pullback Depth (ATR)",
            f"{med_depth_atr:.2f}x ATR",
            f"Translates normal pullback breathing room into {med_depth_atr:.2f} full days of ATR(14) volatility.{ep_atr_str}",
            f"Look for selling exhaustion once price pulls back roughly {med_depth_atr:.1f}x ATR from its recent peak.",
        ],
        [
            "3. 75th Percentile Pullback Depth (%)",
            f"-{p75_depth_pct:.1f}%",
            f"Three out of four valid uptrend pullbacks hold above -{p75_depth_pct:.1f}%; deeper drops signal structural damage.",
            f"Treat -{p75_depth_pct:.1f}% as your outer line in the sand—stand aside if the pullback slices deeper.",
        ],
        [
            "4. Median Recovery Duration (Days to New High)",
            f"{med_recov_days:.0f} trading days",
            f"From the pullback low, this ticker typically needs {med_recov_days:.0f} trading sessions to reclaim its prior swing high.",
            f"Apply a Fröhlich time stop if the trade stalls sideways past {int(med_recov_days) + 2} trading days without progress.",
        ],
        [
            "5. Breakout 'Squat' Rate (% Stalling After Day 1)",
            f"{squat_rate:.0f}% (N={breakout_count})",
            f"{squat_rate:.0f}% of past tight-coil breakouts gave back gains on Day 1 or undercut Day 1's low on Day 2.",
            squat_action,
        ],
        [
            "6. Median Post-Recovery Swing Gain (%)",
            f"+{med_swing_gain:.1f}%",
            f"Once support reclaims, a typical winning wave advances +{med_swing_gain:.1f}% from the pullback trough.{ep_gain_str}",
            f"With a <2.0% stop, target +5R to +{max(4, int(med_swing_gain / 2))}R swings rather than scalping for 1R.",
        ],
        [
            "7. Median Peak 50-SMA Extension (ATR Multiple)",
            f"{med_peak_ext:.1f}x ATR",
            f"Historically, this ticker's rallies exhaust around {med_peak_ext:.1f}x ATR above its 50-day SMA.",
            ext_action,
        ],
        [
            "8. Current Base Length & Depth (60D High-to-Low)",
            f"{base_bars} bars | -{base_depth_pct:.1f}%",
            f"Measures how many trading days ({base_bars}d) and how deep (-{base_depth_pct:.1f}%) the current consolidation has digested.",
            base_action,
        ],
        [
            "9. VCP Volatility Contraction (ATR10/ATR50 & 3D Spread)",
            f"Ratio: {atr_ratio:.2f} | 3D: {spread_3d_pct:.1f}%",
            f"Compares short-term 10D volatility to 50D volatility ({atr_ratio:.2f}x) and the last 3 days' total price range ({spread_3d_pct:.1f}%).",
            vcp_action,
        ],
        [
            "10. Pocket Pivots (15D) & Volume Dry-Up (VDU)",
            f"5D PP: {pp5_cnt} | 10D PP: {pp10_cnt} | VDU: {vdu_ratio:.2f}x",
            f"Counts institutional accumulation volume spikes over the past 15 sessions alongside today's volume ratio ({vdu_ratio:.2f}x 20D avg).",
            pp_action,
        ],
        [
            "11. 20D Up/Down Volume Ratio",
            f"{ud_vol_ratio:.2f}x",
            "Compares total volume on up-closes vs. down-closes over the past 20 trading days (>1.20x signals net accumulation).",
            "Favor long setups when 20D Up/Down Volume exceeds 1.20x; reduce size if distribution volume (<0.90x) dominates.",
        ],
        [
            "12. KID Alpha Ratio (SPY / QQQ) & RS-Divergence Posture",
            f"SPY: {edges['alpha_spy']:.2f}x | QQQ: {edges['alpha_qqq']:.2f}x",
            f"1-year weighted momentum vs. benchmarks ({edges['posture_label']}).",
            "Prioritize tickers with Alpha >= 1.30x holding higher lows while QQQ chops; skip laggards below 1.00x.",
        ],
    ]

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

    return {
        "ma_rows": ma_rows,
        "confluence_row": ["Support Confluence Zone", confluence_str],
        "metric_rows": metric_rows,
        "dna_label": dna_label,
        "is_shakeout_prone": is_shakeout_prone,
        "med_peak_ext": med_peak_ext,
        "best_trail_ma": best_trail_ma,
        "best_trail_r": best_trail_r,
        "trail_avgs": trail_avgs,
        "overnight_gap_risk_pct": overnight_gap_risk_pct,
    }


# ==============================================================================
# 5. 5-MINUTE TACTICAL ENTRY & <2.0% STOP SIMULATOR (ALL 7 ANALOGUE PATHWAYS)
# ==============================================================================
def analyze_5m_triggers(
    df_daily: pd.DataFrame, df_5m: pd.DataFrame, max_stop_pct: float = 0.02, is_shakeout_prone: bool = True
) -> dict:
    """Evaluates all 7 analogue-labeled intraday entry pathways under the <= 2.0% stop cap."""
    pathway_names = [
        "1. Opening Range Break (1m / 5m ORB — Kullamägi / TEM Jan '25, LAES Dec 11 '24)",
        "2. Intraday Pullback / Handshake (AVWAP / EMA Reclaim — Luk / AMX Sep '25, UCTT Apr 2 '26)",
        "3. 5m 6/20 EMA Bullish Cross (ARM Apr 7 '26, MU Apr 13 '26, PLTR Aug 6 '26)",
        "4. 5m 6/20 MACD Bullish Cross (ARM Apr 7 '26, PLTR Aug 6 '26, UCTT Apr 2 '26)",
        "5. Gap-Down Pullback into Daily 20E / 50S / 200S (UCTT Apr 2 '26, ARM Apr 7 '26, PLTR Aug 6 '26)",
        "6. Gap-Up Pullback to Prior-Day High (STM Apr 6 '26, NBIS Apr 6 '26)",
        "7. 50-SMA / Prior-Day-Low Undercut & Reversal (MU Apr 13 '26, FROG Bar-2 Reversal)",
    ]
    stats = {name: {"n": 0, "wins_2r": 0, "net_r": [], "mfe_pct": []} for name in pathway_names}

    if df_5m.empty:
        empty_rows = [[n, 0, "-", "-", "-", "Insufficient 5m data — use daily levels."] for n in pathway_names]
        return {
            "rows": empty_rows,
            "game_plan": "No 5m data — use Daily MA / AVWAP Reclaim",
            "primary_trigger": "Daily MA Reclaim",
        }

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
        if not (d_prev["Close"] > d_prev["SMA50"] or d_prev["Close"] > d_prev["SMA200"]):
            continue

        prev_close = float(d_prev["Close"])
        prev_day_high = float(d_prev["High"])
        prev_day_low = float(d_prev["Low"])
        prev_day_mid = (prev_day_high + prev_day_low) / 2.0
        prev_ema20 = float(d_prev["EMA20"])
        prev_sma50 = float(d_prev["SMA50"])
        prev_sma200 = float(d_prev["SMA200"])

        first_bar = day_bars.iloc[0]
        open_px = float(first_bar["Open"])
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
        if open_px >= prev_day_mid:
            for b in range(1, min(7, len(day_bars))):
                bar = day_bars.iloc[b]
                if bar["High"] > or_high:
                    entry = max(float(bar["Open"]), or_high + 0.01)
                    stop = max(or_low, entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[0], b, entry, stop)
                    break

        # Pathway 2: Intraday Pullback / Handshake
        morning_low = float(day_bars.iloc[:6]["Low"].min())
        if morning_low < open_px:
            for b in range(2, min(18, len(day_bars) - 1)):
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

        # Pathway 5: Gap-Down Pullback into Daily 20E / 50S / 200S (UCTT / ARM Archetype)
        if open_px <= prev_close * 0.995:
            daily_mas = [m for m in [prev_ema20, prev_sma50, prev_sma200] if not np.isnan(m) and m > 0]
            for b in range(0, min(14, len(day_bars) - 1)):
                bar = day_bars.iloc[b]
                nxt = day_bars.iloc[b + 1]
                touched_ma = any(abs(float(bar["Low"]) - m) / m <= 0.008 for m in daily_mas)
                if touched_ma and bar["Close"] >= bar["Open"] and nxt["High"] > bar["High"]:
                    entry = max(float(nxt["Open"]), float(bar["High"]) + 0.01)
                    lod_so_far = float(day_bars.iloc[: b + 2]["Low"].min())
                    stop = max(lod_so_far, entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[4], b + 1, entry, stop)
                    break

        # Pathway 6: Gap-Up Pullback to Prior-Day High (STM / NBIS Archetype)
        if open_px >= prev_close * 1.005 and open_px > prev_day_high:
            for b in range(1, min(14, len(day_bars) - 1)):
                bar = day_bars.iloc[b]
                nxt = day_bars.iloc[b + 1]
                kissed_pdh = float(bar["Low"]) <= prev_day_high * 1.006 and float(bar["Close"]) >= prev_day_high * 0.994
                if kissed_pdh and nxt["High"] > bar["High"]:
                    entry = max(float(nxt["Open"]), float(bar["High"]) + 0.01)
                    lod_so_far = float(day_bars.iloc[: b + 2]["Low"].min())
                    stop = max(lod_so_far, entry * (1.0 - max_stop_pct + 0.001))
                    record_sim(pathway_names[5], b + 1, entry, stop)
                    break

        # Pathway 7: 50-SMA / Prior-Day-Low Undercut & Reversal (FROG Bar-2 / MU Undercut Archetype)
        if len(day_bars) >= 4:
            b1 = day_bars.iloc[0]
            b2 = day_bars.iloc[1]
            b3 = day_bars.iloc[2]
            undercut_key = (float(b1["Low"]) < prev_day_low) or (
                not np.isnan(prev_sma50) and float(b1["Low"]) < prev_sma50
            )
            b1_red = float(b1["Close"]) < float(b1["Open"])
            b2_snapback = float(b2["Close"]) > float(b2["Open"]) and float(b2["Low"]) >= float(b1["Low"]) * 0.997
            if undercut_key and b1_red and b2_snapback and float(b3["High"]) > float(b2["High"]):
                entry = max(float(b3["Open"]), float(b2["High"]) + 0.01)
                lod_2b = min(float(b1["Low"]), float(b2["Low"]))
                stop = max(lod_2b, entry * (1.0 - max_stop_pct + 0.001))
                record_sim(pathway_names[6], 2, entry, stop)
            else:
                for b in range(2, min(20, len(day_bars) - 1)):
                    cur_b = day_bars.iloc[b]
                    prv_b = day_bars.iloc[b - 1]
                    nxt_b = day_bars.iloc[b + 1]
                    had_pdl_undercut = float(day_bars.iloc[: b + 1]["Low"].min()) < prev_day_low
                    if had_pdl_undercut and prv_b["EMA6_5m"] <= prv_b["EMA20_5m"] and cur_b["EMA6_5m"] > cur_b["EMA20_5m"]:
                        if nxt_b["High"] > cur_b["High"]:
                            entry = max(float(nxt_b["Open"]), float(cur_b["High"]) + 0.01)
                            lod_so_far = float(day_bars.iloc[: b + 2]["Low"].min())
                            stop = max(lod_so_far, entry * (1.0 - max_stop_pct + 0.001))
                            record_sim(pathway_names[6], b + 1, entry, stop)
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

    action_hints = {
        pathway_names[0]: "Buy 1m/5m ORH break only on smooth surfers opening in upper half of tight coil.",
        pathway_names[1]: "Let morning dip test daily EMA/AVWAP, then buy first 5m higher-low reclaim.",
        pathway_names[2]: "Wait for 5m 6 EMA to cross above 20 EMA and buy the crossover candle's high break.",
        pathway_names[3]: "Enter on 5m 6/20 MACD bullish cross bar high break to catch early V-shaped turns.",
        pathway_names[4]: "On gap-down opens into daily 20E/50S/200S after market bottoms, buy bounce with LOD stop.",
        pathway_names[5]: "On gap-up breakouts, skip wide ORB and buy intraday retest of prior-day high with LOD stop.",
        pathway_names[6]: "When 50-SMA or prior-day low flushes at open and snaps back on Bar 2 (or 6/20 cross), buy reclaim.",
    }

    rows = []
    for item in scored:
        hint = action_hints.get(item["name"], "")
        if item["n"] == 0:
            verdict = f"No <2.0% setups in 60d — {hint}"
        elif item["name"] == ranked[0]["name"]:
            verdict = f"PRIMARY TRIGGER ({item['avg_r']:+.2f}R) — {hint}"
        elif item["name"] == ranked[1]["name"]:
            verdict = f"SECONDARY TRIGGER ({item['avg_r']:+.2f}R) — {hint}"
        elif "ORB" in item["name"] and is_shakeout_prone:
            verdict = f"AVOID 9:30 CHASE (Shakeout DNA) — {hint}"
        else:
            verdict = f"Situational ({item['avg_r']:+.2f}R) — {hint}"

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
# 6. OPTION C: 4-TIER RISK MATRIX (D/C/B/A), 8 FIXED STOP-% REFS & SECTION 3C
# ==============================================================================
def _calc_tier_cell(entry: float, stop: float, risk_dollars: float, nlv: float) -> dict:
    """Computes whole shares, notional $, % NLV, actual risk $, and rounding shortfall."""
    rps = entry - stop
    if rps <= 0 or nlv <= 0:
        return {
            "shs": 0,
            "pos_val": 0.0,
            "pos_pct": 0.0,
            "actual_risk": 0.0,
            "shortfall": -1.0,
            "label": "Invalid",
        }
    shs = int(math.floor(risk_dollars / rps))
    pos_val = shs * entry
    pos_pct = pos_val / nlv
    actual_risk = shs * rps
    shortfall = (actual_risk - risk_dollars) / risk_dollars if risk_dollars > 0 else 0.0
    label = f"{shs} shs · ${pos_val:,.0f} ({pos_pct*100:.1f}%)"
    return {
        "shs": shs,
        "pos_val": pos_val,
        "pos_pct": pos_pct,
        "actual_risk": actual_risk,
        "shortfall": shortfall,
        "label": label,
    }


def _calc_guardrail_note(active_calc: dict, active_pct: float, heat_cap_pct: float) -> str:
    """Mirrors Profile_Output!J43:J53 Rounding & Concurrent Margin Check."""
    if active_pct <= 0 or active_calc["shs"] <= 0:
        return "Invalid"
    max_pilots = int(math.floor(round(heat_cap_pct / active_pct, 8)))
    comb_nlv = max_pilots * active_calc["pos_pct"]
    sf_pct = active_calc["shortfall"] * 100.0
    flags = []
    if active_calc["shortfall"] < -0.10:
        flags.append(f"⚠ Round {sf_pct:.0f}%")
    if comb_nlv > 1.00:
        flags.append(f"⚠ Margin {comb_nlv*100:.0f}%")
    if flags:
        return f"{' | '.join(flags)} (max {max_pilots}×)"
    return f"OK ({sf_pct:.0f}% | max {max_pilots}× = {comb_nlv*100:.0f}% NLV)"


def build_stop_and_sizing_ladder(
    df_daily: pd.DataFrame,
    df_5m: pd.DataFrame,
    params: dict,
    daily_dna: dict,
    auto_tier: dict,
) -> dict:
    """
    Outputs:
      - ladder_inputs (3 rows x 3 cols: [tier_name, entry_float, stop_float]) for Profile_Output!A43:C45
        (Preserves live Sheet formulas in D43:J45, Rows 46:53, Row 54, and Rows 58:61!)
      - Full console preview matching Rows 43:53 (3 modeled + 8 fixed Stop-% refs x 4 tiers D/C/B/A)
      - mgmt_rows (6 rows x 3 cols) for Section 3C (Profile_Output!A65:C70)
      - Numeric 4-tier share counts (shs_d, shs_c, shs_b, shs_a) for Profile_History!L2:O2
    """
    last_d = df_daily.iloc[-1]
    trigger_entry = round(float(last_d["High"]) + 0.05, 2)
    nlv = params["nlv"]
    max_stop_pct = params["max_stop_pct"]
    heat_cap_pct = params["heat_cap_pct"]

    td, tc, tb, ta = (
        params["tier_d_pct"],
        params["tier_c_pct"],
        params["tier_b_pct"],
        params["tier_a_pct"],
    )
    rd, rc, rb, ra = (
        round(nlv * td, 2),
        round(nlv * tc, 2),
        round(nlv * tb, 2),
        round(nlv * ta, 2),
    )
    active_risk = round(nlv * auto_tier["pct"], 2)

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
        ("Tier 1: Low of Day (LOD)", lod_ref),
        ("Tier 2: 5-Min Intraday Swing Low", swing_low_5m),
        ("Tier 3: Prior 5-Min Trigger Candle Low", prior_candle_5m),
    ]

    ladder_inputs = []
    console_ladder_rows = []

    recommended_tier = f"Tier 3 (Capped at {max_stop_pct*100:.1f}%)"
    rec_stop_px = round(trigger_entry * (1.0 - max_stop_pct), 2)
    rec_stop_pct = max_stop_pct * 100.0
    found_valid = False

    for tier_name, raw_stop in tiers:
        stop_px = raw_stop if raw_stop < trigger_entry else round(trigger_entry * 0.985, 2)
        dist_pct = ((trigger_entry - stop_px) / trigger_entry) * 100.0
        is_valid = (dist_pct > 0) and (dist_pct <= (max_stop_pct * 100.0))

        # Exact payload written to Profile_Output!A43:C45 (keeps Sheet formulas live)
        ladder_inputs.append([tier_name, float(trigger_entry), float(stop_px)])

        cd = _calc_tier_cell(trigger_entry, stop_px, rd, nlv)
        cc = _calc_tier_cell(trigger_entry, stop_px, rc, nlv)
        cb = _calc_tier_cell(trigger_entry, stop_px, rb, nlv)
        ca = _calc_tier_cell(trigger_entry, stop_px, ra, nlv)
        c_act = _calc_tier_cell(trigger_entry, stop_px, active_risk, nlv)
        note = _calc_guardrail_note(c_act, auto_tier["pct"], heat_cap_pct)

        if is_valid and not found_valid:
            found_valid = True
            recommended_tier = tier_name
            rec_stop_px = stop_px
            rec_stop_pct = dist_pct
            valid_flag = "YES (Use This)"
        elif is_valid:
            valid_flag = "YES"
        else:
            valid_flag = "NO (Capped / Too Wide)"

        console_ladder_rows.append(
            [
                tier_name,
                f"${trigger_entry:.2f}",
                f"${stop_px:.2f}",
                f"{dist_pct:.2f}%",
                valid_flag,
                cd["label"],
                cc["label"],
                cb["label"],
                ca["label"],
                note,
            ]
        )

    # Exact 4-tier share counts at the active recommended stop (or max_stop_pct cap fallback)
    shs_d = _calc_tier_cell(trigger_entry, rec_stop_px, rd, nlv)["shs"]
    shs_c = _calc_tier_cell(trigger_entry, rec_stop_px, rc, nlv)["shs"]
    shs_b = _calc_tier_cell(trigger_entry, rec_stop_px, rb, nlv)["shs"]
    shs_a = _calc_tier_cell(trigger_entry, rec_stop_px, ra, nlv)["shs"]

    # Console preview for all 8 fixed Stop (%) reference rows (matches Profile_Output!A46:J53)
    for sp in DEFAULT_FIXED_STOP_PCTS:
        ref_stop = round(trigger_entry * (1.0 - sp), 2)
        cd = _calc_tier_cell(trigger_entry, ref_stop, rd, nlv)
        cc = _calc_tier_cell(trigger_entry, ref_stop, rc, nlv)
        cb = _calc_tier_cell(trigger_entry, ref_stop, rb, nlv)
        ca = _calc_tier_cell(trigger_entry, ref_stop, ra, nlv)
        c_act = _calc_tier_cell(trigger_entry, ref_stop, active_risk, nlv)
        note = _calc_guardrail_note(c_act, auto_tier["pct"], heat_cap_pct)
        console_ladder_rows.append(
            [
                f"Ref: {sp*100:.2f}% Fixed Stop",
                f"${trigger_entry:.2f}",
                f"${ref_stop:.2f}",
                f"{sp*100:.2f}%",
                "REF (≤Cap)" if sp <= max_stop_pct else "NO (>Cap)",
                cd["label"],
                cc["label"],
                cb["label"],
                ca["label"],
                note,
            ]
        )

    sma50_now = float(last_d["SMA50"])
    atr14_now = float(last_d["ATR14"])
    ema21_now = float(last_d["EMA21"])
    ema10_now = float(last_d["EMA10"])
    med_peak_ext = daily_dna["med_peak_ext"]
    ticker_peak_px = sma50_now + (med_peak_ext * atr14_now)
    trim_7x_px = sma50_now + (7.0 * atr14_now)
    trim_9x_px = sma50_now + (9.0 * atr14_now)
    addon_trigger_px = trigger_entry + 1.5 * (trigger_entry - rec_stop_px)

    best_ma = daily_dna["best_trail_ma"]
    best_r = daily_dna["best_trail_r"]
    avgs = daily_dna["trail_avgs"]
    gap_risk = daily_dna["overnight_gap_risk_pct"]

    trim_rule = (
        f"Because this ticker typically peaks at {med_peak_ext:.1f}x ATR (${ticker_peak_px:.2f}), trim 20-30% early near ${ticker_peak_px:.2f} rather than waiting for 7x ATR (${trim_7x_px:.2f})."
        if med_peak_ext < 6.0
        else f"Trim 20% at 7x ATR (${trim_7x_px:.2f}) & move stop to BE; trim another 20% at 9x ATR (${trim_9x_px:.2f}) into parabolic strength."
    )
    gap_rule = (
        f"Elevated overnight gap risk ({gap_risk:.1f}% of uptrend days gap down >2.0%) — sell 25-33% before the 4:00 PM close if up +1.5R intraday."
        if gap_risk >= 6.0
        else f"Low overnight gap-down frequency ({gap_risk:.1f}% >2.0% gaps) — safe to hold full core runner overnight once stop is at BE."
    )

    tier_tag = f"{max_stop_pct*100:.1f}% Cap" if not found_valid else recommended_tier.split(":")[0]

    mgmt_rows = [
        [
            "Tranche 1 (Pilot Entry — 4 Risk Tiers)",
            (
                f"{td*100:.1f}%: {shs_d} | {tc*100:.1f}%: {shs_c} | {tb*100:.1f}%: {shs_b} | {ta*100:.1f}%: {shs_a} shs @ ${trigger_entry:.2f} "
                f"| Stop ${rec_stop_px:.2f} (-{rec_stop_pct:.2f}%)"
            ),
            (
                f"Active/Rec Tier: {auto_tier['label']} — start with {td*100:.2f}% (${rd:.0f}) / "
                f"{tc*100:.2f}% (${rc:.0f}) / {tb*100:.2f}% (${rb:.0f}) / {ta*100:.2f}% (${ra:.0f}) risk on your primary 5m trigger."
            ),
        ],
        [
            "Tranche 2 (Confirmed Add-On)",
            (
                f"Unlock ONLY above +1.5R (${addon_trigger_px:.2f}) with Tranche 1 stop at BE (${trigger_entry:.2f}) "
                f"| Add Risk: Paired Tier (Sec. 3B)"
            ),
            (
                f"Never average down; add the paired Tranche 2 risk tier from Section 3B above "
                f"({params['addon_d_pct']*100:.2f}% / {params['addon_c_pct']*100:.2f}% / {params['addon_b_pct']*100:.2f}% / {params['addon_a_pct']*100:.2f}%) "
                f"only after Tranche 1 proves itself and moves to $0 open risk."
            ),
        ],
        [
            "Trim Targets (7x & 9x ATR vs. Ticker Peak)",
            f"Ticker Peak ({med_peak_ext:.1f}x ATR): ${ticker_peak_px:.2f} | 7x ATR: ${trim_7x_px:.2f} | 9x ATR: ${trim_9x_px:.2f}",
            trim_rule,
        ],
        [
            "Core Runner Guardrail (Default 21E -> 10E)",
            f"21 EMA: ${ema21_now:.2f} | 10 EMA: ${ema10_now:.2f}",
            f"Hold core shares until a daily close below 21 EMA (${ema21_now:.2f}), tightening to 10 EMA (${ema10_now:.2f}) once extended.",
        ],
        [
            "Ticker-Optimized Trailing MA (3–5Y Backtest Winner)",
            f"Winner: {best_ma} (Avg {best_r:+.2f}R | 10E: {avgs['10 EMA']:+.2f}R, 21E: {avgs['21 EMA']:+.2f}R, 50S: {avgs['50 SMA']:+.2f}R)",
            f"Over {params['lookback_years']}Y of Stage-2 runs, trailing daily closes below the {best_ma} captured the highest average R-multiple on this stock.",
        ],
        [
            "Overnight Gap-Through Risk (>2.0% Gap-Down %)",
            f"{gap_risk:.1f}% of Stage-2 sessions opened >2.0% below prior close",
            gap_rule,
        ],
    ]

    pilot_summary = (
        f"{td*100:.1f}%: {shs_d} | {tc*100:.1f}%: {shs_c} | {tb*100:.1f}%: {shs_b} | {ta*100:.1f}%: {shs_a} shs @ ${trigger_entry:.2f} "
        f"({tier_tag}: -{rec_stop_pct:.2f}% | Rec: {auto_tier['short_pct']} | Add @ +1.5R BE)"
    )

    return {
        "ladder_inputs": ladder_inputs,
        "console_ladder_rows": console_ladder_rows,
        "mgmt_rows": mgmt_rows,
        "pilot_summary": pilot_summary,
        "recommended_tier": recommended_tier,
        "rec_stop_pct": rec_stop_pct,
        "shs_d": shs_d,
        "shs_c": shs_c,
        "shs_b": shs_b,
        "shs_a": shs_a,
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
    daily_dna = analyze_daily_personality(df_daily, lookback_years=params["lookback_years"], edges=edges)
    tactical_5m = analyze_5m_triggers(
        df_daily,
        df_5m,
        max_stop_pct=params["max_stop_pct"],
        is_shakeout_prone=daily_dna["is_shakeout_prone"],
    )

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

    auto_tier = determine_auto_tier(edges, angle_state, params)
    sizing = build_stop_and_sizing_ladder(df_daily, df_5m, params, daily_dna, auto_tier)

    avwap_summary = (
        f"3-Anchor VWAPs: Cat ${df_daily.attrs['avwap_cat']:.2f} ({df_daily.attrs['avwap_cat_date']}) | "
        f"High ${df_daily.attrs['avwap_high']:.2f} ({df_daily.attrs['avwap_high_date']}) | "
        f"Low ${df_daily.attrs['avwap_low']:.2f} ({df_daily.attrs['avwap_low_date']})"
    )

    header_row = [
        "TECHNICAL PATTERN PROFILE — ON-DEMAND DOSSIER",
        f"Ticker: {ticker}",
        f"Updated (ET): {now_str}",
        f"Last Close: ${last['Close']:.2f}",
        f"20D ADR%: {last['ADR20_pct']:.2f}%",
        f"ATR(14): ${last['ATR14']:.2f}",
        f"50-SMA Ext: {last['Ext_50_ATR']:.2f}x ATR ({last['Ext_50_Pct']:+.1f}%)",
        f"% Below 52W High: -{last['Pct_Below_52W']:.1f}%",
        avwap_summary,
    ]

    # 4 columns ONLY (A5:D5) so Profile_Output!E5 stays a live Sheet formula
    scorecard_row = [
        edges["summary_str"],
        angle_scorecard_cell,
        daily_dna["dna_label"],
        tactical_5m["game_plan"],
    ]

    # 15 columns (A:O) matching upgraded Profile_History (Col P holds Full Archive Snapshot ID)
    history_row = [
        now_str,
        ticker,
        round(float(last["Close"]), 2),
        f"'{edges['edges_passed']}/7",
        angle_state,
        raw_angles_str,
        daily_dna["dna_label"],
        tactical_5m["primary_trigger"],
        sizing["recommended_tier"],
        f"{sizing['rec_stop_pct']:.2f}%",
        auto_tier["short_pct"],
        sizing["shs_d"],
        sizing["shs_c"],
        sizing["shs_b"],
        sizing["shs_a"],
    ]

    payload = {
        "schema_version": "option_c_70row_4tier",
        "ticker": ticker,
        "timestamp_et": now_str,
        "auto_tier": auto_tier["label"],
        "header_row": header_row,
        "scorecard_row": scorecard_row,
        "pilot_summary": sizing["pilot_summary"],
        "ma_rows": daily_dna["ma_rows"],
        "confluence_row": daily_dna["confluence_row"],
        "metric_rows": daily_dna["metric_rows"],
        "trigger_5m_rows": tactical_5m["rows"],
        "ladder_inputs": sizing["ladder_inputs"],   # A43:C45 ONLY (preserves live formulas!)
        "mgmt_rows": sizing["mgmt_rows"],           # A65:C70 (Section 3C)
        "history_row": history_row,                 # Profile_History A2:O2 (Col P = Snapshot ID)
    }

    print("\n" + "=" * 108)
    print(" | ".join(header_row[1:]))
    print("=" * 108)
    print(f"EDGES ACTIVE : {scorecard_row[0]}")
    print(f"ANGLE REGIME : {scorecard_row[1]}")
    print(f"DAILY DNA    : {scorecard_row[2]}")
    print(f"5M GAME PLAN : {scorecard_row[3]}")
    print(f"AUTO TIER    : {auto_tier['label']} | Heat Cap: {params['heat_cap_pct']*100:.2f}%")
    print(f"PILOT SIZING : {sizing['pilot_summary']}")
    print(f"CONFLUENCE   : {daily_dna['confluence_row'][1]}")
    print("=" * 108)
    print("\n--- SECTION 1A: DAILY MA ANGLES & UNDERCUT/RECOVERY MATRIX (WITH 200-SMA) ---")
    print(
        pd.DataFrame(
            daily_dna["ma_rows"],
            columns=["MA", "Level", "Angle", "State", "Surf%", "Undercut+Recov%", "Fail%", "N"],
        ).to_string(index=False)
    )
    print("\n--- SECTION 2: 5-MINUTE ENTRY TRIGGER SCORECARD (ALL 7 PATHWAYS) ---")
    print(
        pd.DataFrame(
            tactical_5m["rows"],
            columns=["5m Entry Pathway", "N", "Win->+2R", "Avg Net R", "Avg MFE", "Verdict & Action Rule"],
        ).to_string(index=False)
    )
    td_lbl = f"D:{params['tier_d_pct']*100:.2f}%"
    tc_lbl = f"C:{params['tier_c_pct']*100:.2f}%"
    tb_lbl = f"B:{params['tier_b_pct']*100:.2f}%"
    ta_lbl = f"A:{params['tier_a_pct']*100:.2f}%"
    print("\n--- SECTION 3A: MODELED STOPS + 8 FIXED STOP-% REFS (4-TIER MATRIX) ---")
    print(
        pd.DataFrame(
            sizing["console_ladder_rows"],
            columns=["Stop Tier", "Entry", "Stop", "Dist%", "Valid?", td_lbl, tc_lbl, tb_lbl, ta_lbl, "Rounding/Margin"],
        ).to_string(index=False)
    )

    if PERSONALITY_WEBHOOK_URL and "http" in PERSONALITY_WEBHOOK_URL:
        res = requests.post(PERSONALITY_WEBHOOK_URL, json=payload, timeout=25)
        print(f"\nPushed 70-row (4-tier) dossier to Google Sheet: {res.text}")
    else:
        with open("latest_ticker_profile.json", "w") as f:
            json.dump(payload, f, indent=2)
        print("\nSaved local output to latest_ticker_profile.json (Webhook URL not yet set).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="On-Demand Technical Pattern Profile Engine (Option C / 70-Row 4-Tier)")
    parser.add_argument("--ticker", type=str, default=None, help="Override ticker symbol (e.g. CRWD)")
    parser.add_argument("--source", type=str, default=None, choices=["yfinance", "ibkr"], help="5m data source")
    args = parser.parse_args()
    run_profile(cli_ticker=args.ticker, cli_source=args.source)
