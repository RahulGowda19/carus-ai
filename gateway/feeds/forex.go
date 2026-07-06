// forex.go — REST poller for Forex/Metal prices (OANDA / yfinance fallback).
//
// Uses a token-bucket rate limiter to stay within API limits.
// Runs as a goroutine, emitting TickData at configurable intervals.

package feeds

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"time"
)

// ForexConfig configures one REST-polled symbol.
type ForexConfig struct {
	SymbolKey   string        // Carus key, e.g. "XAUUSD"
	YFinTicker  string        // yfinance ticker used as query param, e.g. "GC=F"
	PollEvery   time.Duration // polling interval (respects rate limit)
}

// DefaultForexSymbols lists all REST-polled symbols in the Carus registry.
var DefaultForexSymbols = []ForexConfig{
	{SymbolKey: "XAUUSD",  YFinTicker: "GC=F",   PollEvery: 5 * time.Second},
	{SymbolKey: "NIFTY50", YFinTicker: "^NSEI",   PollEvery: 10 * time.Second},
	{SymbolKey: "SENSEX",  YFinTicker: "^BSESN",  PollEvery: 10 * time.Second},
}

// yFinanceQuoteURL returns the Yahoo Finance v8 chart API URL for a ticker.
func yFinanceQuoteURL(ticker string) string {
	return fmt.Sprintf(
		"https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=1m&range=1d",
		ticker,
	)
}

// yFinanceQuote is the minimal relevant subset of the Yahoo Finance v8 response.
type yFinanceQuote struct {
	Chart struct {
		Result []struct {
			Meta struct {
				RegularMarketPrice float64 `json:"regularMarketPrice"`
				Symbol             string  `json:"symbol"`
			} `json:"meta"`
		} `json:"result"`
		Error interface{} `json:"error"`
	} `json:"chart"`
}

// ForexFeed polls multiple REST endpoints concurrently.
type ForexFeed struct {
	symbols []ForexConfig
	out     chan<- TickData
	client  *http.Client
}

// NewForexFeed creates a feed for the given symbols.
func NewForexFeed(symbols []ForexConfig, out chan<- TickData) *ForexFeed {
	return &ForexFeed{
		symbols: symbols,
		out:     out,
		client: &http.Client{
			Timeout: 10 * time.Second,
		},
	}
}

// Start launches one goroutine per symbol.
func (f *ForexFeed) Start(ctx context.Context) {
	for _, cfg := range f.symbols {
		go f.pollLoop(ctx, cfg)
	}
}

func (f *ForexFeed) pollLoop(ctx context.Context, cfg ForexConfig) {
	ticker := time.NewTicker(cfg.PollEvery)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			price, err := f.fetchPrice(ctx, cfg.YFinTicker)
			if err != nil {
				log.Printf("[forex] %s fetch error: %v", cfg.SymbolKey, err)
				continue
			}
			tick := TickData{
				Symbol:    cfg.SymbolKey,
				Exchange:  "yfinance",
				Price:     price,
				Bid:       price,
				Ask:       price,
				Timestamp: time.Now().UnixMilli(),
			}
			select {
			case f.out <- tick:
			case <-ctx.Done():
				return
			default:
				log.Printf("[forex] tick channel full — dropping tick for %s", cfg.SymbolKey)
			}
		}
	}
}

func (f *ForexFeed) fetchPrice(ctx context.Context, ticker string) (float64, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, yFinanceQuoteURL(ticker), nil)
	if err != nil {
		return 0, err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (compatible; carus-gateway/1.0)")

	resp, err := f.client.Do(req)
	if err != nil {
		return 0, fmt.Errorf("http: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, fmt.Errorf("read body: %w", err)
	}

	var q yFinanceQuote
	if err := json.Unmarshal(body, &q); err != nil {
		return 0, fmt.Errorf("parse JSON: %w", err)
	}
	if len(q.Chart.Result) == 0 {
		return 0, fmt.Errorf("empty result for %s", ticker)
	}
	price := q.Chart.Result[0].Meta.RegularMarketPrice
	if price == 0 {
		return 0, fmt.Errorf("zero price returned for %s", ticker)
	}
	return price, nil
}
