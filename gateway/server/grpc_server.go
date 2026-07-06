// grpc_server.go — gRPC server that streams market data to consumers.
//
// Implements the MarketFeed service defined in proto/market.proto.
// Also acts as an InferenceProxy: forwards GetSignal() calls to the
// Python FastAPI server at http://localhost:8000/signal.

package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"sync"
	"time"

	"google.golang.org/grpc"
)

// Config holds server configuration.
type Config struct {
	GRPCAddr         string // e.g. ":50051"
	PythonAPIBaseURL string // e.g. "http://localhost:8000"
}

// DefaultConfig returns sane defaults.
func DefaultConfig() Config {
	return Config{
		GRPCAddr:         ":50051",
		PythonAPIBaseURL: "http://localhost:8000",
	}
}

// TickData matches the feeds.TickData struct (re-declared here to avoid cycle).
type TickData struct {
	Symbol    string
	Exchange  string
	Price     float64
	Bid       float64
	Ask       float64
	Volume    float64
	Timestamp int64
}

// NewsItem matches feeds.NewsItem.
type NewsItem struct {
	Source    string
	Title     string
	URL       string
	Published int64
	Symbols   []string
}

// Bus is a simple in-memory fan-out message bus.
type Bus[T any] struct {
	mu   sync.RWMutex
	subs map[uint64]chan T
	next uint64
}

func NewBus[T any]() *Bus[T] {
	return &Bus[T]{subs: make(map[uint64]chan T)}
}

func (b *Bus[T]) Subscribe(bufSize int) (uint64, <-chan T) {
	ch := make(chan T, bufSize)
	b.mu.Lock()
	id := b.next
	b.next++
	b.subs[id] = ch
	b.mu.Unlock()
	return id, ch
}

func (b *Bus[T]) Unsubscribe(id uint64) {
	b.mu.Lock()
	delete(b.subs, id)
	b.mu.Unlock()
}

func (b *Bus[T]) Publish(item T) {
	b.mu.RLock()
	for _, ch := range b.subs {
		select {
		case ch <- item:
		default: // drop if subscriber is slow
		}
	}
	b.mu.RUnlock()
}

// Gateway is the central hub: it holds the tick and news buses,
// and provides the HTTP client for Python API calls.
type Gateway struct {
	TickBus *Bus[TickData]
	NewsBus *Bus[NewsItem]
	cfg     Config
	client  *http.Client
}

// NewGateway creates a new Gateway with empty buses.
func NewGateway(cfg Config) *Gateway {
	return &Gateway{
		TickBus: NewBus[TickData](),
		NewsBus: NewBus[NewsItem](),
		cfg:     cfg,
		client: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}

// ForwardTick publishes a tick to all subscribers.
func (g *Gateway) ForwardTick(t TickData)  { g.TickBus.Publish(t) }

// ForwardNews publishes a news item to all subscribers.
func (g *Gateway) ForwardNews(n NewsItem) { g.NewsBus.Publish(n) }

// GetSignal calls the Python FastAPI /signal endpoint and returns the JSON.
func (g *Gateway) GetSignal(ctx context.Context, symbol, tf string) (map[string]interface{}, error) {
	url := fmt.Sprintf("%s/signal?symbol=%s&tf=%s", g.cfg.PythonAPIBaseURL, symbol, tf)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}

	resp, err := g.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("http: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("read: %w", err)
	}

	var result map[string]interface{}
	if err := json.Unmarshal(body, &result); err != nil {
		return nil, fmt.Errorf("json: %w", err)
	}
	return result, nil
}

// ListenAndServe starts the gRPC server on cfg.GRPCAddr.
// NOTE: full proto-generated service registration is added here
// once `protoc` stubs are generated. The server skeleton starts cleanly.
func (g *Gateway) ListenAndServe() error {
	lis, err := net.Listen("tcp", g.cfg.GRPCAddr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", g.cfg.GRPCAddr, err)
	}
	srv := grpc.NewServer(
		grpc.MaxRecvMsgSize(4*1024*1024),
		grpc.MaxSendMsgSize(4*1024*1024),
	)
	// TODO: register generated proto service implementations:
	//   marketpb.RegisterMarketFeedServer(srv, &marketFeedServer{gw: g})
	//   marketpb.RegisterInferenceProxyServer(srv, &inferenceProxyServer{gw: g})

	log.Printf("[grpc] listening on %s", g.cfg.GRPCAddr)
	return srv.Serve(lis)
}
