"""
Real-time financial news feed (multi-symbol).

Fetches headlines from free public RSS feeds in a background thread.
No API key required.  Feeds and keywords are pulled from the symbol
registry (src/symbols.py) so adding a new market is a registry change,
not a code change here.

Each NewsFeed instance is locked to one symbol.  Different symbols use
disjoint feeds + keyword filters; the app keeps a per-symbol cache.
"""

import feedparser
import threading
import time
import logging
import os
import sys
from collections import deque
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(__file__))
import symbols as sym

log = logging.getLogger(__name__)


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
    Runs a background thread that polls a symbol's RSS feeds every `poll_s`
    seconds.  Thread-safe.  Call `.latest(n)` to get the most recent n items.
    """

    def __init__(self, symbol_key: str, poll_s: int = 60, max_items: int = 200):
        self.symbol = sym.get(symbol_key)
        self._items: deque[NewsItem] = deque(maxlen=max_items)
        self._seen: set = set()
        self._lock = threading.Lock()
        self._poll_s = poll_s
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"NewsFeed-{self.symbol.key}")
        self._running = False

    def start(self):
        self._running = True
        self._thread.start()
        log.info("NewsFeed[%s] started — polling every %ds",
                 self.symbol.key, self._poll_s)

    def stop(self):
        self._running = False

    def latest(self, n: int = 10):
        with self._lock:
            items = list(self._items)
        return items[-n:]

    def all_text(self, n: int = 10) -> str:
        return "\n".join(it.text() for it in self.latest(n))

    def _is_relevant(self, title: str, summary: str) -> bool:
        combined = (title + " " + summary).lower()
        return any(kw in combined for kw in self.symbol.news_keywords)

    def _fetch_once(self):
        new_count = 0
        for source, url in self.symbol.news_feeds.items():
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
                log.debug("RSS error %s/%s: %s", self.symbol.key, source, e)
        if new_count:
            log.info("NewsFeed[%s]: +%d new items", self.symbol.key, new_count)

    def _run(self):
        while self._running:
            try:
                self._fetch_once()
            except Exception as e:
                log.warning("NewsFeed[%s] poll error: %s", self.symbol.key, e)
            time.sleep(self._poll_s)


# Module-level cache — one feed per symbol.
_feeds: dict[str, NewsFeed] = {}
_feeds_lock = threading.Lock()


def get_feed(poll_s: int = 60, symbol_key: str = None) -> NewsFeed:
    """Get-or-create the singleton NewsFeed for `symbol_key`."""
    key = (symbol_key or sym.DEFAULT_SYMBOL).upper()
    with _feeds_lock:
        if key not in _feeds:
            _feeds[key] = NewsFeed(symbol_key=key, poll_s=poll_s)
            _feeds[key].start()
        return _feeds[key]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    target = (sys.argv[1].upper() if len(sys.argv) > 1 else sym.DEFAULT_SYMBOL)
    feed = NewsFeed(symbol_key=target, poll_s=30)
    feed.start()
    time.sleep(35)
    items = feed.latest(20)
    print(f"\n[{target}] {len(items)} relevant news items:\n")
    for it in items:
        print(f"  {it.published:%Y-%m-%d %H:%M}  [{it.source}]  {it.title}")
