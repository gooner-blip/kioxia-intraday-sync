import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

TICKER = "285A.T"
OUT_DIR = Path("data/kioxia")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GAS_WEBAPP_URL = os.getenv("GAS_WEBAPP_URL", "").strip()
GAS_TOKEN = os.getenv("GAS_TOKEN", "").strip()
CHUNK_SIZE = 500

COLS = [
    "DatetimeStr", "TradeDate", "TimeJST",
    "Open", "High", "Low", "Close", "Volume",
    "MA5", "MA25", "VWAP",
]


def fetch_and_calc(interval: str, period: str) -> pd.DataFrame:
    df = yf.download(TICKER, period=period, interval=interval, auto_adjust=False, progress=False)
    if df.empty:
        return pd.DataFrame(columns=COLS)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
    else:
        df.index = df.index.tz_convert("Asia/Tokyo")

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    df = df[df["Volume"] > 0].sort_index()

    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA25"] = df["Close"].rolling(25).mean()

    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = typical_price * df["Volume"]
    trade_date = df.index.tz_localize(None).normalize()

    cum_pv = pv.groupby(trade_date).cumsum()
    cum_vol = df["Volume"].groupby(trade_date).cumsum()
    df["VWAP"] = np.where(cum_vol > 0, cum_pv / cum_vol, np.nan)

    df = df.reset_index().rename(columns={df.index.name or "index": "Datetime"})
    df["TradeDate"] = df["Datetime"].dt.strftime("%Y-%m-%d")
    df["TimeJST"] = df["Datetime"].dt.strftime("%H:%M")
    df["DatetimeStr"] = df["Datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")

    return df[COLS]


def save_local_csv(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    if path.exists():
        old_df = pd.read_csv(path)
        merged = pd.concat([old_df, df], ignore_index=True)
    else:
        merged = df.copy()

    merged = (
        merged.drop_duplicates(subset=["DatetimeStr"], keep="last")
        .sort_values("DatetimeStr")
        .reset_index(drop=True)
    )
    merged.to_csv(path, index=False)
    return merged


def sanitize_rows(df: pd.DataFrame) -> list[list]:
    rows = []
    for rec in df.to_dict(orient="records"):
        row = []
        for c in COLS:
            v = rec.get(c)
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                row.append("")
            elif isinstance(v, (np.integer, np.floating)):
                row.append(v.item())
            else:
                row.append(v)
        rows.append(row)
    return rows


def post_to_gas(interval: str, df: pd.DataFrame) -> None:
    if not GAS_WEBAPP_URL or not GAS_TOKEN:
        raise RuntimeError("GAS_WEBAPP_URL または GAS_TOKEN が未設定です。")

    rows = sanitize_rows(df)
    total_appended = 0

    for i in range(0, len(rows), CHUNK_SIZE):
        chunk = rows[i : i + CHUNK_SIZE]
        payload = {
            "token": GAS_TOKEN,
            "interval": interval,
            "rows": chunk,
        }
        resp = requests.post(
            GAS_WEBAPP_URL,
            data=json.dumps(payload),
            headers={"Content-Type": "text/plain;charset=utf-8"},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data.get("ok"):
            raise RuntimeError(f"GAS error ({interval}): {data}")
        total_appended += int(data.get("appended", 0))

    print(f"[{interval}] synced rows={len(rows)}, appended={total_appended}")


def main() -> None:
    df_5m = fetch_and_calc("5m", "60d")
    merged_5m = save_local_csv(df_5m, OUT_DIR / "285A_5m.csv")
    post_to_gas("5m", merged_5m.tail(1500))

    df_1m = fetch_and_calc("1m", "7d")
    merged_1m = save_local_csv(df_1m, OUT_DIR / "285A_1m.csv")
    post_to_gas("1m", merged_1m)


if __name__ == "__main__":
    main()
