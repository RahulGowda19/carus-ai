// news.go — Concurrent RSS fetcher replacing Python news_feed.py.
//
// One goroutine per RSS source; deduplicates via content hash.
// Pushes new NewsItem structs into the shared channel.

package feeds

import (
	"context"
	"crypto/md5"
	"encoding/xml"
	"fmt"
	"io"
	"log"
	"net/http"
	"sync"
	"time"
)

// RSSFeed describes one RSS source.
type RSSFeed struct {
	Name     string
	URL      string
	Symbols  []string // Carus symbol keys this source is relevant to
	PollEvery time.Duration
}

// DefaultNewsFeeds maps to the feeds already defined in Python's symbols.py.
var DefaultNewsFeeds = []RSSFeed{
	// Gold / XAUUSD
	{
		Name:      "yahoo_gold",
		URL:       "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC%3DF&region=US&lang=en-US",
		Symbols:   []string{"XAUUSD"},
		PollEvery: 60 * time.Second,
	},
	{
		Name:      "kitco",
		URL:       "https://www.kitco.com/rss/KitcoNews.xml",
		Symbols:   []string{"XAUUSD"},
		PollEvery: 90 * time.Second,
	},
	// Nifty / Sensex
	{
		Name:      "et_markets",
		URL:       "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
		Symbols:   []string{"NIFTY50", "SENSEX"},
		PollEvery: 60 * time.Second,
	},
	{
		Name:      "moneycontrol",
		URL:       "https://www.moneycontrol.com/rss/marketsnews.xml",
		Symbols:   []string{"NIFTY50", "SENSEX"},
		PollEvery: 90 * time.Second,
	},
}

// rssChannel is the XML root for an RSS 2.0 feed.
type rssChannel struct {
	XMLName xml.Name  `xml:"rss"`
	Items   []rssItem `xml:"channel>item"`
}

type rssItem struct {
	Title   string `xml:"title"`
	Link    string `xml:"link"`
	PubDate string `xml:"pubDate"`
	Desc    string `xml:"description"`
}

// NewsFetcher manages all RSS goroutines with deduplication.
type NewsFetcher struct {
	feeds  []RSSFeed
	out    chan<- NewsItem
	seen   map[[16]byte]struct{} // md5 content hash → dedup
	mu     sync.Mutex
	client *http.Client
}

// NewNewsFetcher creates a fetcher for all configured RSS feeds.
func NewNewsFetcher(feeds []RSSFeed, out chan<- NewsItem) *NewsFetcher {
	return &NewsFetcher{
		feeds: feeds,
		out:   out,
		seen:  make(map[[16]byte]struct{}),
		client: &http.Client{
			Timeout: 15 * time.Second,
		},
	}
}

// Start launches one goroutine per RSS feed.
func (f *NewsFetcher) Start(ctx context.Context) {
	for _, feed := range f.feeds {
		go f.pollLoop(ctx, feed)
	}
}

func (f *NewsFetcher) pollLoop(ctx context.Context, feed RSSFeed) {
	tick := time.NewTicker(feed.PollEvery)
	defer tick.Stop()

	// fetch immediately on start
	f.fetchAndEmit(ctx, feed)

	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			f.fetchAndEmit(ctx, feed)
		}
	}
}

func (f *NewsFetcher) fetchAndEmit(ctx context.Context, feed RSSFeed) {
	items, err := f.fetchRSS(ctx, feed.URL)
	if err != nil {
		log.Printf("[news] %s fetch error: %v", feed.Name, err)
		return
	}

	for _, item := range items {
		h := md5.Sum([]byte(item.Title + item.Link))

		f.mu.Lock()
		_, already := f.seen[h]
		if !already {
			f.seen[h] = struct{}{}
		}
		f.mu.Unlock()

		if already {
			continue
		}

		pub := parseRSSTime(item.PubDate)
		news := NewsItem{
			Source:    feed.Name,
			Title:     item.Title,
			URL:       item.Link,
			Summary:   item.Desc,
			Published: pub,
			Symbols:   feed.Symbols,
		}

		select {
		case f.out <- news:
		case <-ctx.Done():
			return
		default:
			log.Printf("[news] news channel full — dropping item from %s", feed.Name)
		}
	}
}

func (f *NewsFetcher) fetchRSS(ctx context.Context, rawURL string) ([]rssItem, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (compatible; carus-gateway/1.0)")

	resp, err := f.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("http get: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read body: %w", err)
	}

	var ch rssChannel
	if err := xml.Unmarshal(body, &ch); err != nil {
		return nil, fmt.Errorf("xml parse: %w", err)
	}
	return ch.Items, nil
}

// parseRSSTime converts an RFC 1123 / RFC 822 date string to Unix millis.
func parseRSSTime(s string) int64 {
	formats := []string{
		time.RFC1123Z,
		time.RFC1123,
		"Mon, 02 Jan 2006 15:04:05 -0700",
		"02 Jan 2006 15:04:05 -0700",
	}
	for _, f := range formats {
		if t, err := time.Parse(f, s); err == nil {
			return t.UnixMilli()
		}
	}
	return time.Now().UnixMilli()
}
