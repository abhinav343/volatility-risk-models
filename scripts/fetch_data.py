"""Download daily S&P 500 index levels and the VIX (Yahoo Finance via yfinance), 2000-2025."""
from pathlib import Path

import yfinance as yf

if __name__ == "__main__":
    d = yf.download(["^GSPC", "^VIX"], start="2000-01-01", end="2025-12-31", auto_adjust=True, progress=False)["Close"]
    d = d.rename(columns={"^GSPC": "SPX", "^VIX": "VIX"})[["SPX", "VIX"]].dropna()
    out = Path(__file__).resolve().parents[1] / "data" / "spx_vix.csv"
    out.parent.mkdir(exist_ok=True)
    d.to_csv(out, float_format="%.4f")
    print(f"saved {len(d)} days to {out}")
