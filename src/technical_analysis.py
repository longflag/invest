"""
고급 기술적 분석 엔진
13가지 핵심 기술 지표를 활용한 종합 분석
"""

import pandas as pd
import numpy as np
from typing import Optional


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """모든 기술 지표를 한 번에 계산"""
    df = df.copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0, index=df.index)

    # 1. 이동평균선 (SMA & EMA)
    for period in [5, 10, 20, 50, 100, 200]:
        df[f"SMA_{period}"] = close.rolling(window=period).mean()
        df[f"EMA_{period}"] = close.ewm(span=period, adjust=False).mean()

    # 2. RSI (Relative Strength Index)
    for period in [14, 21]:
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, np.nan)
        df[f"RSI_{period}"] = 100 - (100 / (1 + rs))

    # 3. MACD (Moving Average Convergence Divergence)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    # 4. Bollinger Bands
    for period in [20]:
        sma = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        df[f"BB_Upper_{period}"] = sma + (std * 2)
        df[f"BB_Middle_{period}"] = sma
        df[f"BB_Lower_{period}"] = sma - (std * 2)
        df[f"BB_Width_{period}"] = (df[f"BB_Upper_{period}"] - df[f"BB_Lower_{period}"]) / sma
        df[f"BB_Pct_{period}"] = (close - df[f"BB_Lower_{period}"]) / (df[f"BB_Upper_{period}"] - df[f"BB_Lower_{period}"])

    # 5. Stochastic Oscillator
    for period in [14]:
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        df[f"Stoch_K_{period}"] = 100 * (close - lowest_low) / (highest_high - lowest_low)
        df[f"Stoch_D_{period}"] = df[f"Stoch_K_{period}"].rolling(window=3).mean()

    # 6. ADX (Average Directional Index)
    _compute_adx(df, high, low, close, period=14)

    # 7. ATR (Average True Range)
    for period in [14]:
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df[f"ATR_{period}"] = tr.rolling(window=period).mean()
        df[f"ATR_Pct_{period}"] = df[f"ATR_{period}"] / close * 100

    # 8. OBV (On Balance Volume)
    if volume.sum() > 0:
        obv = pd.Series(0.0, index=df.index)
        for i in range(1, len(df)):
            if close.iloc[i] > close.iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i - 1]
        df["OBV"] = obv
        df["OBV_SMA_20"] = df["OBV"].rolling(window=20).mean()

    # 9. Williams %R
    for period in [14]:
        highest_high = high.rolling(window=period).max()
        lowest_low = low.rolling(window=period).min()
        df[f"Williams_R_{period}"] = -100 * (highest_high - close) / (highest_high - lowest_low)

    # 10. CCI (Commodity Channel Index)
    for period in [20]:
        tp = (high + low + close) / 3
        sma_tp = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        df[f"CCI_{period}"] = (tp - sma_tp) / (0.015 * mad)

    # 11. ROC (Rate of Change)
    for period in [10, 21]:
        df[f"ROC_{period}"] = ((close - close.shift(period)) / close.shift(period)) * 100

    # 12. MFI (Money Flow Index) - 거래량 가중 RSI
    if volume.sum() > 0:
        tp = (high + low + close) / 3
        mf = tp * volume
        pos_mf = pd.Series(0.0, index=df.index)
        neg_mf = pd.Series(0.0, index=df.index)
        for i in range(1, len(df)):
            if tp.iloc[i] > tp.iloc[i - 1]:
                pos_mf.iloc[i] = mf.iloc[i]
            else:
                neg_mf.iloc[i] = mf.iloc[i]
        pos_mf_sum = pos_mf.rolling(window=14).sum()
        neg_mf_sum = neg_mf.rolling(window=14).sum()
        mfr = pos_mf_sum / neg_mf_sum.replace(0, np.nan)
        df["MFI_14"] = 100 - (100 / (1 + mfr))

    # 13. Ichimoku Cloud
    nine_high = high.rolling(window=9).max()
    nine_low = low.rolling(window=9).min()
    df["Ichimoku_Tenkan"] = (nine_high + nine_low) / 2

    twentysix_high = high.rolling(window=26).max()
    twentysix_low = low.rolling(window=26).min()
    df["Ichimoku_Kijun"] = (twentysix_high + twentysix_low) / 2

    df["Ichimoku_Senkou_A"] = ((df["Ichimoku_Tenkan"] + df["Ichimoku_Kijun"]) / 2).shift(26)

    fiftytwo_high = high.rolling(window=52).max()
    fiftytwo_low = low.rolling(window=52).min()
    df["Ichimoku_Senkou_B"] = ((fiftytwo_high + fiftytwo_low) / 2).shift(26)

    # 14. VWAP (Volume Weighted Average Price) - 최근 20일
    if volume.sum() > 0:
        tp = (high + low + close) / 3
        cum_tp_vol = (tp * volume).rolling(window=20).sum()
        cum_vol = volume.rolling(window=20).sum()
        df["VWAP_20"] = cum_tp_vol / cum_vol.replace(0, np.nan)

    # 15. Parabolic SAR (간소화 버전)
    df["PSAR"] = _compute_parabolic_sar(high, low, close)

    return df


def _compute_adx(df: pd.DataFrame, high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    """ADX 계산"""
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=period).mean()
    plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr.replace(0, np.nan))

    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    df[f"ADX_{period}"] = dx.rolling(window=period).mean()
    df[f"Plus_DI_{period}"] = plus_di
    df[f"Minus_DI_{period}"] = minus_di


def _compute_parabolic_sar(high: pd.Series, low: pd.Series, close: pd.Series,
                           af_start: float = 0.02, af_step: float = 0.02, af_max: float = 0.2) -> pd.Series:
    """Parabolic SAR 계산"""
    length = len(close)
    psar = pd.Series(index=close.index, dtype=float)
    if length < 2:
        return psar

    bull = True
    af = af_start
    ep = float(low.iloc[0])
    hp = float(high.iloc[0])
    lp = float(low.iloc[0])
    psar.iloc[0] = float(high.iloc[0])

    for i in range(1, length):
        if bull:
            psar.iloc[i] = psar.iloc[i - 1] + af * (hp - psar.iloc[i - 1])
            psar.iloc[i] = min(psar.iloc[i], float(low.iloc[i - 1]))
            if i >= 2:
                psar.iloc[i] = min(psar.iloc[i], float(low.iloc[i - 2]))

            if float(low.iloc[i]) < psar.iloc[i]:
                bull = False
                psar.iloc[i] = hp
                lp = float(low.iloc[i])
                af = af_start
            else:
                if float(high.iloc[i]) > hp:
                    hp = float(high.iloc[i])
                    af = min(af + af_step, af_max)
        else:
            psar.iloc[i] = psar.iloc[i - 1] + af * (lp - psar.iloc[i - 1])
            psar.iloc[i] = max(psar.iloc[i], float(high.iloc[i - 1]))
            if i >= 2:
                psar.iloc[i] = max(psar.iloc[i], float(high.iloc[i - 2]))

            if float(high.iloc[i]) > psar.iloc[i]:
                bull = True
                psar.iloc[i] = lp
                hp = float(high.iloc[i])
                af = af_start
            else:
                if float(low.iloc[i]) < lp:
                    lp = float(low.iloc[i])
                    af = min(af + af_step, af_max)

    return psar


def get_indicator_summary(df: pd.DataFrame) -> dict:
    """최신 지표값 요약"""
    if df.empty:
        return {}

    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    close = float(latest["Close"])

    summary = {
        "close": close,
        "sma_20": _safe_float(latest, "SMA_20"),
        "sma_50": _safe_float(latest, "SMA_50"),
        "sma_100": _safe_float(latest, "SMA_100"),
        "sma_200": _safe_float(latest, "SMA_200"),
        "ema_20": _safe_float(latest, "EMA_20"),
        "ema_50": _safe_float(latest, "EMA_50"),
        "rsi_14": _safe_float(latest, "RSI_14"),
        "rsi_21": _safe_float(latest, "RSI_21"),
        "macd": _safe_float(latest, "MACD"),
        "macd_signal": _safe_float(latest, "MACD_Signal"),
        "macd_hist": _safe_float(latest, "MACD_Hist"),
        "macd_hist_prev": _safe_float(prev, "MACD_Hist"),
        "bb_upper": _safe_float(latest, "BB_Upper_20"),
        "bb_lower": _safe_float(latest, "BB_Lower_20"),
        "bb_pct": _safe_float(latest, "BB_Pct_20"),
        "bb_width": _safe_float(latest, "BB_Width_20"),
        "stoch_k": _safe_float(latest, "Stoch_K_14"),
        "stoch_d": _safe_float(latest, "Stoch_D_14"),
        "adx": _safe_float(latest, "ADX_14"),
        "plus_di": _safe_float(latest, "Plus_DI_14"),
        "minus_di": _safe_float(latest, "Minus_DI_14"),
        "atr": _safe_float(latest, "ATR_14"),
        "atr_pct": _safe_float(latest, "ATR_Pct_14"),
        "williams_r": _safe_float(latest, "Williams_R_14"),
        "cci": _safe_float(latest, "CCI_20"),
        "roc_10": _safe_float(latest, "ROC_10"),
        "roc_21": _safe_float(latest, "ROC_21"),
        "mfi": _safe_float(latest, "MFI_14"),
        "ichimoku_tenkan": _safe_float(latest, "Ichimoku_Tenkan"),
        "ichimoku_kijun": _safe_float(latest, "Ichimoku_Kijun"),
        "ichimoku_senkou_a": _safe_float(latest, "Ichimoku_Senkou_A"),
        "ichimoku_senkou_b": _safe_float(latest, "Ichimoku_Senkou_B"),
        "psar": _safe_float(latest, "PSAR"),
    }

    if "VWAP_20" in df.columns:
        summary["vwap"] = _safe_float(latest, "VWAP_20")
    if "OBV" in df.columns:
        summary["obv"] = _safe_float(latest, "OBV")
        summary["obv_sma"] = _safe_float(latest, "OBV_SMA_20")

    return summary


def _safe_float(row, col: str) -> Optional[float]:
    """안전한 float 변환"""
    try:
        val = row[col]
        if pd.isna(val):
            return None
        return float(val)
    except (KeyError, TypeError, ValueError):
        return None
