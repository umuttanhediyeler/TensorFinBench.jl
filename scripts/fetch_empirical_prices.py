"""
One-time downloader for freezing historical daily adjusted close prices
for the empirical correlation regimes specified in experiments.toml.
Source priority: (1) yfinance if installed, (2) Stooq public daily CSV,
(3) Yahoo Finance chart endpoint with cookie session.
"""

import csv
import datetime
import io
import json
import os
import subprocess
import time

TICKERS = [
    "AAPL", "MSFT", "NVDA", "ORCL",  # Technology
    "JPM",  "BAC",  "GS",   "WFC",   # Financials
    "XOM",  "CVX",  "COP",  "SLB",   # Energy
    "JNJ",  "PFE",  "UNH",  "MRK",   # Healthcare
]

REGIMES = [
    ("2017", "2017-01-01", "2017-12-31"),  # normal_low_vol
    ("2020", "2020-01-01", "2020-12-31"),  # crisis_high_corr
]

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def fetch_via_yfinance(year: str, start: str, end: str) -> dict[str, dict[str, float]] | None:
    try:
        import yfinance as yf  # type: ignore
    except ImportError:
        return None

    try:
        os.makedirs("/tmp/tfb_yf_tz_cache", exist_ok=True)
        yf.set_tz_cache_location("/tmp/tfb_yf_tz_cache")
    except Exception:
        pass

    end_exclusive = f"{int(year) + 1}-01-01"
    df = yf.download(
        TICKERS,
        start=start,
        end=end_exclusive,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty or "Close" not in df:
        return None

    close = df["Close"]
    out: dict[str, dict[str, float]] = {}
    for tk in TICKERS:
        if tk not in close.columns:
            return None
        s = close[tk].dropna()
        out[tk] = {idx.strftime("%Y-%m-%d"): float(val) for idx, val in s.items()}
        if len(out[tk]) < 245:
            return None
    return out


def fetch_ticker_stooq(ticker: str, start: str, end: str) -> dict[str, float] | None:
    d1 = start.replace("-", "")
    d2 = end.replace("-", "")
    url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&d1={d1}&d2={d2}&i=d"
    proc = subprocess.run(
        ["curl", "-sL", "-A", USER_AGENT, "--max-time", "25", url],
        capture_output=True,
        text=True,
        check=False,
    )
    text = proc.stdout.strip()
    if not text.startswith("Date,"):
        return None

    series: dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        day = (row.get("Date") or "").strip()
        val = (row.get("Close") or "").strip()
        if day and val:
            series[day] = float(val)
    return series if len(series) >= 245 else None


def fetch_via_stooq(start: str, end: str) -> dict[str, dict[str, float]] | None:
    out: dict[str, dict[str, float]] = {}
    for tk in TICKERS:
        series = fetch_ticker_stooq(tk, start, end)
        if series is None:
            return None
        out[tk] = series
        time.sleep(0.4)
    return out


def fetch_via_yahoo_cookie(start: str, end: str) -> dict[str, dict[str, float]] | None:
    p1 = int(datetime.datetime.fromisoformat(start).replace(tzinfo=datetime.timezone.utc).timestamp())
    p2 = int(datetime.datetime.fromisoformat(end).replace(tzinfo=datetime.timezone.utc).timestamp()) + 86400
    cookie_jar = "/tmp/tfb_yahoo_cookies.txt"

    subprocess.run(
        ["curl", "-sL", "-A", USER_AGENT, "-c", cookie_jar, "--max-time", "15", "https://fc.yahoo.com"],
        capture_output=True,
        text=True,
        check=False,
    )
    crumb_proc = subprocess.run(
        ["curl", "-sL", "-A", USER_AGENT, "-b", cookie_jar, "--max-time", "15",
         "https://query1.finance.yahoo.com/v1/test/getcrumb"],
        capture_output=True,
        text=True,
        check=False,
    )
    crumb = crumb_proc.stdout.strip()
    if not crumb or "<" in crumb:
        return None

    out: dict[str, dict[str, float]] = {}
    for tk in TICKERS:
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}"
            f"?period1={p1}&period2={p2}&interval=1d&events=div,splits&crumb={crumb}"
        )
        proc = subprocess.run(
            ["curl", "-sL", "-A", USER_AGENT, "-b", cookie_jar, "--max-time", "20", url],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            payload = json.loads(proc.stdout)
            res = payload["chart"]["result"][0]
            ts = res["timestamp"]
            adj = res["indicators"]["adjclose"][0]["adjclose"]
            series = {
                datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%d"): float(v)
                for t, v in zip(ts, adj)
                if v is not None
            }
            if len(series) < 245:
                return None
            out[tk] = series
        except Exception:
            return None
        time.sleep(0.25)
    return out


def main() -> None:
    os.makedirs("data", exist_ok=True)
    provenance_lines = [
        f'fetched_utc = "{datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}"',
    ]

    for year, start, end in REGIMES:
        used_source = None
        all_series = fetch_via_yfinance(year, start, end)
        if all_series is not None:
            used_source = "yahoo_finance_yfinance_auto_adjust"
        else:
            all_series = fetch_via_stooq(start, end)
            if all_series is not None:
                used_source = "stooq_daily_adjusted_close"
            else:
                all_series = fetch_via_yahoo_cookie(start, end)
                if all_series is not None:
                    used_source = "yahoo_finance_chart_crumb_adjclose"

        if all_series is None:
            raise RuntimeError(
                f"All data sources failed for {year}. Install yfinance (`pip3 install yfinance`) and re-run."
            )

        common_dates = sorted(set.intersection(*(set(all_series[tk].keys()) for tk in TICKERS)))
        if len(common_dates) < 245:
            raise RuntimeError(f"Insufficient overlapping trading days for {year}: {len(common_dates)}")

        out_path = f"data/raw_prices_{year}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Date"] + TICKERS)
            for day in common_dates:
                writer.writerow([day] + [f"{all_series[tk][day]:.8f}" for tk in TICKERS])

        provenance_lines.append(f'source_{year} = "{used_source}"')
        provenance_lines.append(f'trading_days_{year} = {len(common_dates)}')
        print(f"[OK] {out_path} ({used_source}) -> {len(common_dates)} trading days, {len(TICKERS)} tickers")

    with open("data/data_provenance.toml", "w", encoding="utf-8") as fh:
        fh.write("\n".join(provenance_lines) + "\n")


if __name__ == "__main__":
    main()
