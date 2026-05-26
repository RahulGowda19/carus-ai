"""
Real-time financial news feed for gold / macro markets.

Fetches headlines from free public RSS feeds in a background thread.
No API key required. The latest headlines are stored in a thread-safe
deque and consumed by the LLM sentiment pipeline.

Sources (all free, no API key):
  - Yahoo Finance gold futures (GC=F)
  - MarketWatch commodities
  - Reuters business (public RSS)
  - Kitco gold news
  - CNBC economy
"""

import feedparser
import threading
import time
import logging
from collections import deque
from datetime import datetime, timezone

log = logging.getLogger(__name__)

RSS_FEEDS = {
    "yahoo_gold":    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC%3DF&region=US&lang=en-US",
    "yahoo_silver":  "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SI%3DF&region=US&lang=en-US",
    "marketwatch":   "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "reuters_biz":   "https://feeds.reuters.com/reuters/businessNews",
    "kitco":         "https://www.kitco.com/rss/",
    "cnbc_economy":  "https://feeds.nbcnews.com/nbcnews/public/economy",
    "investing_com": "https://www.investing.com/rss/news_25.rss",
}

# Gold / macro keywords to filter relevant headlines.
KEYWORDS = {
    "gold", "xau", "gc=f", "bullion", "precious metal",
    "fed", "federal reserve", "interest rate", "inflation", "cpi",
    "dollar", "usd", "dxy", "treasury", "yield",
    "safe haven", "risk off", "risk on", "geopolit",
    "war", "conflict", "sanction", "oil", "commodity",
    "powell", "fomc", "boj", "ecb", "central bank",
}


class NewsItem:
    __slots__ = ("title", "summary", "source", "published", "url")

    def __init__(self, title, summary, source, published, url):
        self.title = title
        self.summary = summary[:300] if summary else ""
        self.source = source
        self.published = published
        self.url = url

    def text(self):
        return f"[{self.source}] {self.title}. {self.summary}"

    def __repr__(self):
        return f"NewsItem({self.published:%H:%M} {self.source}: {self.title[:60]})"


class NewsFeed:
    """
    Runs a background thread that polls RSS feeds every `poll_s` seconds.
    Thread-safe. Call `.latest(n)` to get the most recent n headlines.
    """

    def __init__(self, poll_s=60, max_items=200):
        self._items: deque[NewsItem] = deque(maxlen=max_items)
        self._seen: set = set()
        self._lock = threading.Lock()
        self._poll_s = poll_s
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._running = False

    def start(self):
        self._running = True
        self._thread.start()
        log.info("NewsFeed started — polling every %ds", self._poll_s)

    def stop(self):
        self._running = False

    def latest(self, n=10) -> list[NewsItem]:
        with self._lock:
            items = list(self._items)
        return items[-n:]

    def all_text(self, n=10) -> str:
        return "\n".join(it.text() for it in self.latest(n))

    def _is_relevant(self, title: str, summary: str) -> bool:
        combined = (title + " " + summary).lower()
        return any(kw in combined for kw in KEYWORDS)

    def _fetch_once(self):
        new_count = 0
        for source, url in RSS_FEEDS.items():
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:10]:
                    uid = getattr(entry, "id", entry.get("link", entry.get("title", "")))
                    if uid in self._seen:
                        continue
                    title = entry.get("title", "")
                    summary = entry.get("summary", entry.get("description", ""))
                    if not self._is_relevant(title, summary):
                        continue
                    try:
                        published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                    except Exception:
                        published = datetime.now(timezone.utc)
                    item = NewsItem(title, summary, source, published, entry.get("link", ""))
                    self._seen.add(uid)
                    with self._lock:
                        self._items.append(item)
                    new_count += 1
            except Exception as e:
                log.debug("RSS error %s: %s", source, e)
        if new_count:
            log.info("NewsFeed: +%d new items", new_count)

    def _run(self):
        while self._running:
            try:
                self._fetch_once()
            except Exception as e:
                log.warning("NewsFeed poll error: %s", e)
            time.sleep(self._poll_s)


# Module-level singleton — import and call .start() once.
_feed: NewsFeed | None = None


def get_feed(poll_s=60) -> NewsFeed:
    global _feed
    if _feed is None:
        _feed = NewsFeed(poll_s=poll_s)
        _feed.start()
    return _feed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    feed = NewsFeed(poll_s=30)
    feed.start()
    time.sleep(35)
    items = feed.latest(20)
    print(f"\n{len(items)} relevant news items:\n")
    for it in items:
        print(f"  {it.published:%Y-%m-%d %H:%M}  [{it.source}]  {it.title}")
