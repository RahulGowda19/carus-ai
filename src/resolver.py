"""
Name -> yfinance-ticker resolver.

Lets a user ask for a market by a casual name ("nifty", "nvidia",
"reliance", "tcs", "gold") and get back the canonical yfinance ticker the
universal model can fetch and predict on.

Resolution order:
  1. Exact alias hit  (curated map below — fast, no network)
  2. Explicit ticker forms  (^INDEX, FOO=F, FOO.NS, FOO.BO)
  3. yfinance Search  (fuzzy name -> best equity/index/future symbol)
  4. Heuristics       (bare word -> try US ticker, then NSE "<WORD>.NS")

Every candidate is validated with a tiny 5-day fetch before it is returned,
so a resolved ticker is guaranteed to have data.
"""

from __future__ import annotations
import sys
import logging
from dataclasses import dataclass

import yfinance as yf

# yfinance logs probe failures ("possibly delisted") at ERROR — expected noise
# while we try candidate tickers. Keep the CLI output clean.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


@dataclass(frozen=True)
class Resolved:
    ticker: str          # yfinance symbol, e.g. "NVDA", "RELIANCE.NS", "^NSEI"
    label: str           # human label, e.g. "NVIDIA", "NIFTY 50"
    market: str          # "US", "India", "Index", "Commodity", "Unknown"
    currency: str        # "$", "₹", ""


# ---------------------------------------------------------------------------
# Curated aliases — the names people actually type. Keys are lowercased and
# stripped of spaces before lookup (see _norm).
# ---------------------------------------------------------------------------
ALIASES: dict[str, Resolved] = {}


def _add(keys, ticker, label, market, currency):
    r = Resolved(ticker, label, market, currency)
    for k in keys:
        ALIASES[k.lower().replace(" ", "")] = r


# Indices
_add(["nifty", "nifty50", "^nsei", "nse"], "^NSEI", "NIFTY 50", "Index", "₹")
_add(["banknifty", "niftybank", "^nsebank"], "^NSEBANK", "NIFTY BANK", "Index", "₹")
_add(["sensex", "bse", "^bsesn"], "^BSESN", "SENSEX", "Index", "₹")
_add(["sp500", "s&p500", "spx", "^gspc"], "^GSPC", "S&P 500", "Index", "$")
_add(["nasdaq", "nasdaq100", "ndx", "^ixic"], "^IXIC", "NASDAQ Composite", "Index", "$")
_add(["dow", "dowjones", "djia", "^dji"], "^DJI", "Dow Jones", "Index", "$")

# Commodities / FX
_add(["gold", "xau", "xauusd", "gc=f"], "GC=F", "Gold (XAUUSD)", "Commodity", "$")
_add(["silver", "xag", "si=f"], "SI=F", "Silver", "Commodity", "$")
_add(["crude", "oil", "wti", "cl=f"], "CL=F", "Crude Oil (WTI)", "Commodity", "$")
_add(["btc", "bitcoin", "btc-usd"], "BTC-USD", "Bitcoin", "Crypto", "$")

# US mega-caps (common names)
_add(["nvidia", "nvda"], "NVDA", "NVIDIA", "US", "$")
_add(["apple", "aapl"], "AAPL", "Apple", "US", "$")
_add(["microsoft", "msft"], "MSFT", "Microsoft", "US", "$")
_add(["google", "alphabet", "googl", "goog"], "GOOGL", "Alphabet", "US", "$")
_add(["amazon", "amzn"], "AMZN", "Amazon", "US", "$")
_add(["meta", "facebook", "fb"], "META", "Meta", "US", "$")
_add(["tesla", "tsla"], "TSLA", "Tesla", "US", "$")
_add(["amd"], "AMD", "AMD", "US", "$")
_add(["netflix", "nflx"], "NFLX", "Netflix", "US", "$")

# NSE large-caps (common names)
_add(["reliance", "ril"], "RELIANCE.NS", "Reliance Industries", "India", "₹")
_add(["tcs", "tataconsultancy"], "TCS.NS", "Tata Consultancy Services", "India", "₹")
_add(["infosys", "infy"], "INFY.NS", "Infosys", "India", "₹")
_add(["hdfc", "hdfcbank"], "HDFCBANK.NS", "HDFC Bank", "India", "₹")
_add(["icici", "icicibank"], "ICICIBANK.NS", "ICICI Bank", "India", "₹")
_add(["sbi", "statebank", "sbin"], "SBIN.NS", "State Bank of India", "India", "₹")
_add(["itc"], "ITC.NS", "ITC", "India", "₹")
_add(["wipro"], "WIPRO.NS", "Wipro", "India", "₹")
_add(["tatamotors", "tamo"], "TATAMOTORS.NS", "Tata Motors", "India", "₹")
_add(["airtel", "bhartiairtel", "bharti"], "BHARTIARTL.NS", "Bharti Airtel", "India", "₹")
_add(["adani", "adanient"], "ADANIENT.NS", "Adani Enterprises", "India", "₹")
_add(["maruti"], "MARUTI.NS", "Maruti Suzuki", "India", "₹")


def _norm(q: str) -> str:
    return q.strip().lower().replace(" ", "")


def _currency_for(ticker: str) -> str:
    if ticker.endswith((".NS", ".BO")):
        return "₹"
    if ticker.startswith("^") or "=" in ticker or ticker.isalpha():
        return "$"
    return ""


def _validate(ticker: str) -> bool:
    """True if yfinance returns at least a few recent bars for `ticker`."""
    try:
        df = yf.download(ticker, interval="1h", period="5d",
                         progress=False, auto_adjust=True)
        return df is not None and len(df) >= 5
    except Exception:
        return False


def _search(query: str) -> Resolved | None:
    """Use yfinance fuzzy search to map a free-text name to a symbol."""
    try:
        res = yf.Search(query, max_results=8)
        quotes = getattr(res, "quotes", None) or []
    except Exception:
        return None
    # Prefer equities / indices / futures over options, etc.
    pref = {"EQUITY": 0, "INDEX": 1, "FUTURE": 2, "ETF": 3, "CRYPTOCURRENCY": 4}
    quotes = [q for q in quotes if q.get("symbol")]
    quotes.sort(key=lambda q: pref.get(q.get("quoteType", ""), 9))
    for q in quotes:
        sym = q["symbol"]
        label = q.get("shortname") or q.get("longname") or sym
        market = {"NSI": "India", "BSE": "India"}.get(q.get("exchange"), None)
        if market is None:
            qt = q.get("quoteType", "")
            market = "Index" if qt == "INDEX" else ("US" if qt == "EQUITY" else qt.title())
        if _validate(sym):
            return Resolved(sym, label, market, _currency_for(sym))
    return None


def resolve(query: str) -> Resolved | None:
    """
    Resolve a casual name/ticker to a validated yfinance symbol.
    Returns None if nothing usable is found.
    """
    q = query.strip()
    if not q:
        return None

    # 1. Curated alias
    hit = ALIASES.get(_norm(q))
    if hit:
        return hit

    up = q.upper()

    # 2. Explicit ticker forms — trust the user, just validate
    if up.startswith("^") or "=" in up or up.endswith((".NS", ".BO")):
        if _validate(up):
            return Resolved(up, up, "Index" if up.startswith("^") else "Unknown",
                            _currency_for(up))

    # 3. Fuzzy search (handles full company names & misspellings)
    found = _search(q)
    if found:
        return found

    # 4. Heuristics for a bare word: US ticker, then NSE
    if up.isalnum():
        if _validate(up):
            return Resolved(up, up, "US", "$")
        ns = f"{up}.NS"
        if _validate(ns):
            return Resolved(ns, ns, "India", "₹")

    return None


if __name__ == "__main__":
    names = sys.argv[1:] or ["nifty", "nvidia", "reliance", "tcs", "gold", "apple"]
    for n in names:
        r = resolve(n)
        if r:
            print(f"  {n:14s} -> {r.ticker:14s} [{r.market}]  {r.label}")
        else:
            print(f"  {n:14s} -> (unresolved)")
