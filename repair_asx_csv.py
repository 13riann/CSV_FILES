#!/usr/bin/env python3
"""
Repair an ASX stock CSV by adding latest share prices and trailing-12-month
dividends per share from Yahoo Finance.

IMPORTANT:
Yahoo Finance's dividend event dates are generally EX-DIVIDEND dates, not
cash payment dates. Therefore the DPS field below is explicitly labelled
"TTM Dividend Per Share (Ex-Date Basis)". It is a practical trailing-12-month
dividend measure, but it is NOT proof that cash was paid during that period.

Usage:
    py -m pip install --upgrade yfinance pandas
    py repair_asx_csv.py "Australian_ASX_Stocks-2.csv"

The repaired file is written beside the input as:
    Australian_ASX_Stocks-2_REPAIRED.csv
"""

from pathlib import Path
from datetime import date, timedelta
import sys
import time
import pandas as pd
import yfinance as yf

INPUT_DEFAULT = "Australian_ASX_Stocks-2.csv"
SLEEP_SECONDS = 0.25
RETRIES = 3


def get_symbol_history(symbol):
    """Fetch one year of daily prices and dividend events for one ticker."""
    last_error = None
    for attempt in range(RETRIES):
        try:
            hist = yf.Ticker(symbol).history(
                period="1y",
                interval="1d",
                auto_adjust=False,
                actions=True,
                repair=False,
                raise_errors=True,
            )
            if hist is None or hist.empty:
                return None, "NO_HISTORY"
            return hist, "OK"
        except Exception as exc:
            last_error = str(exc).replace("\n", " ")[:180]
            if attempt < RETRIES - 1:
                time.sleep(2 * (attempt + 1))
    return None, "ERROR: " + (last_error or "unknown error")


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(INPUT_DEFAULT)
    if not input_path.exists():
        raise SystemExit(f"Cannot find input CSV: {input_path.resolve()}")

    df = pd.read_csv(input_path)

    if "Ticker" not in df.columns:
        raise SystemExit("The CSV must contain a column named 'Ticker'.")

    # Preserve the original yield column rather than silently destroying it.
    if "Dividend Yield (%)" in df.columns:
        old_name = "Original Dividend Yield (%)"
        if old_name in df.columns:
            old_name = "Original Dividend Yield (source CSV, %)"
        df = df.rename(columns={"Dividend Yield (%)": old_name})

    # Add new fields. These will be populated from Yahoo Finance where possible.
    new_columns = [
        "Share Price (AUD)",
        "Price Date",
        "TTM Dividend Per Share (Ex-Date Basis, AUD)",
        "Dividend Event Count (TTM)",
        "Recalculated Dividend Yield (%)",
        "Yahoo Data Status",
    ]
    for col in new_columns:
        if col not in df.columns:
            df[col] = pd.NA

    today = date.today()
    cutoff = pd.Timestamp(today - timedelta(days=365))
    total = len(df)

    for i, row in df.iterrows():
        symbol = str(row["Ticker"]).strip()
        if not symbol or symbol.lower() == "nan":
            df.at[i, "Yahoo Data Status"] = "MISSING_TICKER"
            continue

        hist, status = get_symbol_history(symbol)
        if hist is None:
            df.at[i, "Yahoo Data Status"] = status
            print(f"[{i+1}/{total}] {symbol}: {status}")
            time.sleep(SLEEP_SECONDS)
            continue

        # Latest non-null unadjusted close is the quoted share price.
        close = hist["Close"].dropna() if "Close" in hist.columns else pd.Series(dtype=float)
        if not close.empty:
            latest_date = close.index[-1]
            latest_price = float(close.iloc[-1])
            df.at[i, "Share Price (AUD)"] = latest_price
            df.at[i, "Price Date"] = pd.Timestamp(latest_date).date().isoformat()

        # Yahoo dividend event dates are ex-dividend dates. Sum events whose
        # ex-date falls within the trailing 365-day window.
        dividends = hist["Dividends"] if "Dividends" in hist.columns else pd.Series(dtype=float)
        if not dividends.empty:
            div_dates = pd.to_datetime(dividends.index)
            # Remove timezone so it can be compared with the date cutoff.
            if getattr(div_dates, "tz", None) is not None:
                div_dates = div_dates.tz_localize(None)
            valid = (div_dates.date >= cutoff.date()) & (dividends.fillna(0).to_numpy() > 0)
            recent = dividends.to_numpy()[valid]
            dps = float(recent.sum()) if len(recent) else 0.0
            event_count = int(len(recent))
        else:
            dps = 0.0
            event_count = 0

        df.at[i, "TTM Dividend Per Share (Ex-Date Basis, AUD)"] = dps
        df.at[i, "Dividend Event Count (TTM)"] = event_count

        price_value = df.at[i, "Share Price (AUD)"]
        if pd.notna(price_value) and float(price_value) > 0:
            df.at[i, "Recalculated Dividend Yield (%)"] = dps / float(price_value) * 100.0

        if pd.isna(df.at[i, "Share Price (AUD)"]):
            df.at[i, "Yahoo Data Status"] = "NO_PRICE"
        else:
            df.at[i, "Yahoo Data Status"] = (
                "OK - no dividend events found" if event_count == 0
                else "OK"
            )

        print(
            f"[{i+1}/{total}] {symbol}: "
            f"price={df.at[i, 'Share Price (AUD)']} "
            f"TTM_DPS={dps:.4f} "
            f"events={event_count}"
        )
        time.sleep(SLEEP_SECONDS)

    output_path = input_path.with_name(input_path.stem + "_REPAIRED.csv")
    df.to_csv(output_path, index=False)

    print("\nFinished.")
    print(f"Input rows: {total}")
    print(f"Rows with prices: {df['Share Price (AUD)'].notna().sum()}")
    print(f"Rows with Yahoo errors/no history: "
          f"{df['Yahoo Data Status'].astype(str).str.startswith(('ERROR', 'NO_HISTORY')).sum()}")
    print(f"Saved: {output_path.resolve()}")
    print("\nCheck the Yahoo Data Status column before relying on the results.")


if __name__ == "__main__":
    main()
