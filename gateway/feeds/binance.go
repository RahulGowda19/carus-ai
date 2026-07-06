// binance.go — WebSocket client for Binance live tick stream.
//
// Subscribes to the aggTrade stream for each configured symbol.
// Reconnects automatically with exponential back-off.
// Sends parsed TickData structs into the shared channel.

package feeds

import (
	"context"
	"fmt"
	"log"
	"math"
	"net/url"
	"strings"
	"sync"
	"time"

	"nhooyr.io/websocket"
	"nhooyr.io/websocket/wsjson"
)

// BinanceSymbolMap maps Carus symbol keys → Binance stream names.
var BinanceSymbolMap = map[string]string{
	"BTCUSDT": "btcusdt@aggTrade",
	"ETHUSDT": "ethusdt@aggTrade",
	"XAUUSDT": "xauusdt@aggTrade", // Gold-USDT perpetual (some exchanges)
}

const binanceWSBase = "wss://stream.binance.com:9443/ws"

// aggTradeMsg is the raw Binance aggTrade WebSocket message.
type aggTradeMsg struct {
	EventType string `json:"e"`
	Symbol    string `json:"s"`
	Price     string `json:"p"`
	Qty       string `json:"q"`
	TradeTime int64  `json:"T"`
}

// BinanceFeed manages WebSocket connections to Binance.
type BinanceFeed struct {
	symbols []string
	out     chan<- TickData
	wg      sync.WaitGroup
}

// NewBinanceFeed creates a feed that streams ticks for the given Binance symbols.
func NewBinanceFeed(symbols []string, out chan<- TickData) *BinanceFeed {
	return &BinanceFeed{symbols: symbols, out: out}
}

// Start launches one goroutine per symbol.
func (f *BinanceFeed) Start(ctx context.Context) {
	for _, sym := range f.symbols {
		f.wg.Add(1)
		go func(s string) {
			defer f.wg.Done()
			f.subscribe(ctx, s)
		}(sym)
	}
}

// Wait blocks until all goroutines finish (i.e. ctx is cancelled).
func (f *BinanceFeed) Wait() { f.wg.Wait() }

// subscribe streams aggTrade events for one symbol with auto-reconnect.
func (f *BinanceFeed) subscribe(ctx context.Context, symbol string) {
	stream, ok := BinanceSymbolMap[symbol]
	if !ok {
		log.Printf("[binance] unknown symbol %q — skipping", symbol)
		return
	}

	wsURL := url.URL{
		Scheme: "wss",
		Host:   "stream.binance.com:9443",
		Path:   "/ws/" + stream,
	}

	backoff := time.Second
	const maxBackoff = 60 * time.Second

	for {
		select {
		case <-ctx.Done():
			return
		default:
		}

		log.Printf("[binance] connecting: %s", wsURL.String())
		err := f.readLoop(ctx, wsURL.String(), symbol)
		if err != nil {
			if ctx.Err() != nil {
				return // context cancelled — clean exit
			}
			log.Printf("[binance] %s disconnected: %v — reconnecting in %s", symbol, err, backoff)
			select {
			case <-ctx.Done():
				return
			case <-time.After(backoff):
			}
			backoff = time.Duration(math.Min(float64(backoff*2), float64(maxBackoff)))
		} else {
			backoff = time.Second // reset on clean disconnect
		}
	}
}

func (f *BinanceFeed) readLoop(ctx context.Context, wsURL, symbol string) error {
	conn, _, err := websocket.Dial(ctx, wsURL, nil)
	if err != nil {
		return fmt.Errorf("dial: %w", err)
	}
	defer conn.CloseNow() //nolint:errcheck

	for {
		var msg aggTradeMsg
		if err := wsjson.Read(ctx, conn, &msg); err != nil {
			return fmt.Errorf("read: %w", err)
		}

		price := parseFloat(msg.Price)
		qty := parseFloat(msg.Qty)

		tick := TickData{
			Symbol:    strings.ToUpper(msg.Symbol),
			Exchange:  "binance",
			Price:     price,
			Bid:       price, // aggTrade doesn't separate bid/ask
			Ask:       price,
			Volume:    qty,
			Timestamp: msg.TradeTime,
		}

		select {
		case f.out <- tick:
		case <-ctx.Done():
			return nil
		default:
			// Drop if channel full rather than block the WebSocket reader
			log.Printf("[binance] tick channel full — dropping tick for %s", symbol)
		}
	}
}
