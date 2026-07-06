// main.go — Carus AI Go Gateway entry point.
//
// Starts all goroutines:
//   • Binance WebSocket feeds (BTC, ETH)
//   • Forex REST pollers (XAUUSD, Nifty50, Sensex)
//   • Concurrent RSS news fetcher
//   • gRPC server (fan-out bus for ticks + news, InferenceProxy)
//
// Usage:
//   go run ./gateway/
//   go run ./gateway/ --grpc :50051 --api http://localhost:8000

package main

import (
	"context"
	"flag"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/carusai/gateway/feeds"
	"github.com/carusai/gateway/server"
)

func main() {
	grpcAddr := flag.String("grpc", ":50051", "gRPC server listen address")
	apiURL   := flag.String("api", "http://localhost:8000", "Python FastAPI base URL")
	flag.Parse()

	log.SetFlags(log.LstdFlags | log.Lshortfile)
	log.Println("=== Carus AI Go Gateway starting ===")

	// ── Context with graceful shutdown ────────────────────────────────────────
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sig
		log.Println("Shutdown signal received — stopping all feeds…")
		cancel()
	}()

	// ── Shared channels ───────────────────────────────────────────────────────
	tickCh := make(chan feeds.TickData, 1024)
	newsCh := make(chan feeds.NewsItem, 512)

	// ── Gateway hub ───────────────────────────────────────────────────────────
	cfg := server.Config{
		GRPCAddr:         *grpcAddr,
		PythonAPIBaseURL: *apiURL,
	}
	gw := server.NewGateway(cfg)

	// Fan incoming ticks → bus
	go func() {
		for {
			select {
			case t := <-tickCh:
				gw.ForwardTick(server.TickData(t))
			case <-ctx.Done():
				return
			}
		}
	}()

	// Fan incoming news → bus
	go func() {
		for {
			select {
			case n := <-newsCh:
				gw.ForwardNews(server.NewsItem{
					Source:    n.Source,
					Title:     n.Title,
					URL:       n.URL,
					Published: n.Published,
					Symbols:   n.Symbols,
				})
			case <-ctx.Done():
				return
			}
		}
	}()

	// ── Feeds ─────────────────────────────────────────────────────────────────

	// Binance WebSocket (Crypto)
	binanceSymbols := []string{"BTCUSDT", "ETHUSDT"}
	binFeed := feeds.NewBinanceFeed(binanceSymbols, tickCh)
	binFeed.Start(ctx)
	log.Printf("Binance feed started: %v", binanceSymbols)

	// Forex / Metal REST poller
	forexFeed := feeds.NewForexFeed(feeds.DefaultForexSymbols, tickCh)
	forexFeed.Start(ctx)
	log.Printf("Forex/Metal REST feed started: %d symbols", len(feeds.DefaultForexSymbols))

	// RSS news fetcher
	newsFetcher := feeds.NewNewsFetcher(feeds.DefaultNewsFeeds, newsCh)
	newsFetcher.Start(ctx)
	log.Printf("RSS news fetcher started: %d feeds", len(feeds.DefaultNewsFeeds))

	// ── gRPC server (non-blocking) ────────────────────────────────────────────
	go func() {
		if err := gw.ListenAndServe(); err != nil {
			if ctx.Err() == nil { // not a clean shutdown
				log.Fatalf("[grpc] fatal: %v", err)
			}
		}
	}()
	log.Printf("gRPC server listening on %s", *grpcAddr)

	// ── Heartbeat log ─────────────────────────────────────────────────────────
	heartbeat := time.NewTicker(30 * time.Second)
	defer heartbeat.Stop()
	for {
		select {
		case <-ctx.Done():
			log.Println("Gateway stopped cleanly.")
			return
		case <-heartbeat.C:
			log.Printf("[heartbeat] gateway running | tick-ch=%d/%d news-ch=%d/%d",
				len(tickCh), cap(tickCh),
				len(newsCh), cap(newsCh),
			)
		}
	}
}
