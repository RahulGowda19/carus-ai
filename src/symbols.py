"""
Symbol registry — single source of truth for everything that varies per market.

Each entry exposes:
  ticker           yfinance symbol used to fetch OHLCV
  display          short human label shown in UI / logs
  asset_class      one of: "metal", "equity_index"
  currency_symbol  prefix for price formatting ($ / ₹)
  decimals         price decimal places
  llm_topic        short phrase injected into LLM prompts
                   ("gold futures (XAUUSD)" / "Nifty 50 Indian equity index" / ...)
  news_feeds       dict of RSS URLs filtered for this symbol's relevant news
  news_keywords    lowercase tokens used to filter headlines
  data_prefix      filename prefix for raw / featured CSVs (data/<prefix>_h1.csv)
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class Symbol:
    key: str
    ticker: str
    display: str
    asset_class: str
    currency_symbol: str
    decimals: int
    llm_topic: str
    llm_macro_note: str
    news_feeds: Dict[str, str]
    news_keywords: List[str]
    data_prefix: str = field(default="")

    @property
    def models_dir(self) -> str:
        return os.path.join("models", self.key)

    @property
    def processed_dir(self) -> str:
        return os.path.join("processed_data", self.key)

    @property
    def xgb_path(self) -> str:
        return os.path.join(self.models_dir, "xgb_model.pkl")

    @property
    def keras_best_path(self) -> str:
        return os.path.join(self.models_dir, "best_model.keras")

    @property
    def keras_final_path(self) -> str:
        return os.path.join(self.models_dir, "final_model.keras")

    @property
    def scaler_path(self) -> str:
        return os.path.join(self.processed_dir, "scaler.pkl")

    @property
    def features_txt(self) -> str:
        return os.path.join(self.processed_dir, "features.txt")

    def npy(self, name: str) -> str:
        return os.path.join(self.processed_dir, f"{name}.npy")

    def raw_csv(self, tf: str) -> str:
        return os.path.join("data", f"{self.data_prefix}_{tf}.csv")

    def features_csv(self) -> str:
        return os.path.join("data", f"{self.data_prefix}_h1_features.csv")


_XAU_FEEDS = {
    "yahoo_gold":    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC%3DF&region=US&lang=en-US",
    "investing":     "https://www.investing.com/rss/news_25.rss",
    "kitco":         "https://www.kitco.com/rss/KitcoNews.xml",
    "reuters_metals":"https://feeds.reuters.com/reuters/metalsNews",
}
_XAU_KEYWORDS = [
    "gold", "xau", "gc=f", "bullion", "precious metal",
    "fed", "fomc", "rate", "inflation", "cpi", "dollar", "dxy",
    "treasury", "yield", "war", "geopolit", "safe haven",
]

_NIFTY_FEEDS = {
    "yahoo_nifty":      "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5ENSEI&region=IN&lang=en-IN",
    "moneycontrol_mkt": "https://www.moneycontrol.com/rss/marketsnews.xml",
    "moneycontrol_eco": "https://www.moneycontrol.com/rss/economy.xml",
    "et_markets":       "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "et_economy":       "https://economictimes.indiatimes.com/news/economy/rssfeeds/1373380680.cms",
}
_NIFTY_KEYWORDS = [
    "nifty", "nse", "sensex", "bse", "rbi", "indian", "india",
    "rupee", "inr", "fii", "dii", "monetary policy", "repo",
    "inflation", "cpi", "gdp", "earnings", "budget", "fiscal",
    "sebi", "ipo", "midcap", "smallcap",
]

_SENSEX_FEEDS = dict(_NIFTY_FEEDS)
_SENSEX_FEEDS["yahoo_sensex"] = (
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EBSESN&region=IN&lang=en-IN"
)
_SENSEX_KEYWORDS = _NIFTY_KEYWORDS

REGISTRY: Dict[str, Symbol] = {
    "XAUUSD": Symbol(
        key="XAUUSD",
        ticker="GC=F",
        display="XAUUSD",
        asset_class="metal",
        currency_symbol="$",
        decimals=2,
        llm_topic="gold futures (XAUUSD)",
        llm_macro_note=(
            "Gold reacts to: Fed policy, real yields, USD strength (DXY), "
            "inflation prints, geopolitical risk, central-bank buying."
        ),
        news_feeds=_XAU_FEEDS,
        news_keywords=_XAU_KEYWORDS,
        data_prefix="xauusd",
    ),
    "NIFTY50": Symbol(
        key="NIFTY50",
        ticker="^NSEI",
        display="NIFTY 50",
        asset_class="equity_index",
        currency_symbol="₹",
        decimals=2,
        llm_topic="Nifty 50 Indian equity index (^NSEI)",
        llm_macro_note=(
            "Nifty 50 reacts to: RBI monetary policy, INR/USD moves, FII/DII "
            "flows, domestic CPI/GDP, corporate earnings, global risk-on/off, "
            "commodity prices (esp. crude for import-heavy India), US Fed spillovers."
        ),
        news_feeds=_NIFTY_FEEDS,
        news_keywords=_NIFTY_KEYWORDS,
        data_prefix="nifty50",
    ),
    "SENSEX": Symbol(
        key="SENSEX",
        ticker="^BSESN",
        display="SENSEX",
        asset_class="equity_index",
        currency_symbol="₹",
        decimals=2,
        llm_topic="BSE Sensex Indian equity index (^BSESN)",
        llm_macro_note=(
            "Sensex reacts to: RBI monetary policy, INR/USD moves, FII/DII "
            "flows, domestic CPI/GDP, corporate earnings, global risk-on/off, "
            "commodity prices, US Fed spillovers. Tracks 30 large-cap BSE stocks "
            "and correlates closely with Nifty 50."
        ),
        news_feeds=_SENSEX_FEEDS,
        news_keywords=_SENSEX_KEYWORDS,
        data_prefix="sensex",
    ),
}

DEFAULT_SYMBOL = "XAUUSD"


def get(key: str) -> Symbol:
    if key not in REGISTRY:
        raise ValueError(f"Unknown symbol '{key}'. Known: {list(REGISTRY)}")
    return REGISTRY[key]


def keys() -> List[str]:
    return list(REGISTRY.keys())


def as_public_list() -> List[dict]:
    """JSON-safe view for the /api/symbols endpoint."""
    return [
        {
            "key":      s.key,
            "ticker":   s.ticker,
            "display":  s.display,
            "currency": s.currency_symbol,
            "decimals": s.decimals,
        }
        for s in REGISTRY.values()
    ]
