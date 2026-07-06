// feeds.go — shared types and helpers for all feed adapters.

package feeds

import (
	"strconv"
)

// TickData is the unified tick representation passed through the gateway.
// Matches the proto3 TickData message in market.proto.
type TickData struct {
	Symbol    string  // e.g. "XAUUSD"
	Exchange  string  // e.g. "binance", "oanda"
	Price     float64
	Bid       float64
	Ask       float64
	Volume    float64
	Timestamp int64   // Unix millis UTC
}

// NewsItem is the unified news item representation.
type NewsItem struct {
	Source    string
	Title     string
	URL       string
	Summary   string
	Published int64    // Unix millis UTC
	Symbols   []string // relevant Carus symbol keys
}

// parseFloat safely converts a string to float64; returns 0.0 on error.
func parseFloat(s string) float64 {
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0.0
	}
	return f
}
