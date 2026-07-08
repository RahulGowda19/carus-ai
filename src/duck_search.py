import time
from duckduckgo_search import DDGS

def get_market_intelligence(symbol_display: str, asset_class: str, max_results: int = 5) -> list:
    """
    Fetches the latest news and intelligence for a specific market symbol using DuckDuckGo.
    """
    query = f"{symbol_display} {asset_class} market news analysis"
    results = []
    try:
        with DDGS() as ddgs:
            # We use text search which works well for broad analysis
            # In duckduckgo_search >= 6.0.0, the returned items have keys like 'title', 'body', 'href'
            search_results = ddgs.text(query, max_results=max_results)
            if search_results:
                for r in search_results:
                    results.append({
                        "title": r.get("title", ""),
                        "snippet": r.get("body", ""),
                        "url": r.get("href", "")
                    })
        # Sleep slightly to avoid rate-limiting
        time.sleep(1)
    except Exception as e:
        print(f"Failed to fetch market intel for {symbol_display}: {e}")
        
    return results

def get_market_sentiment_score(intel: list) -> float:
    """
    A naive sentiment score based on keyword matching in the search snippets.
    Returns a score between -1.0 (bearish) and 1.0 (bullish).
    """
    bullish_keywords = ["surge", "bull", "rally", "growth", "high", "positive", "buy", "up", "gain", "soar", "jump", "record"]
    bearish_keywords = ["crash", "bear", "drop", "plunge", "low", "negative", "sell", "down", "loss", "tumble", "dip", "fall"]
    
    score = 0.0
    for item in intel:
        text = (item["title"] + " " + item["snippet"]).lower()
        for b in bullish_keywords:
            if b in text.split():
                score += 0.2
        for b in bearish_keywords:
            if b in text.split():
                score -= 0.2
                
    # Bound the score
    return max(-1.0, min(1.0, score))
