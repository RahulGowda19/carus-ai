# Universal Market Predictor (LLM-Graph Architecture)

A next-generation artificial intelligence model designed to predict the entire global financial ecosystem—spanning Stocks, Forex, and Crypto—simultaneously. 

## The "Main Brain" Architecture

The system operates on a dual-engine architecture combining the relational power of Graph Neural Networks (GNNs) with the sequential mastery of Large Language Model (LLM) Transformer layers.

### 1. The Graph Layers (Spatial Correlation)
Instead of looking at assets in isolation, the model views the entire market as a massive interconnected graph. 
- **Nodes**: Represent individual assets (e.g., AAPL, EUR/USD, BTC/USDT).
- **Edges**: Represent dynamic correlations, macroeconomic links, and capital flows.
- **Function**: The Graph layers compute "network states," capturing how a sudden drop in Crypto might ripple into Tech stocks, or how USD strength impacts Forex pairs in real-time.

### 2. The LLM / Transformer Layers (The Main Brain)
The processed market graph state is fed into a massive Transformer-based "LLM" architecture. But instead of predicting the next word in a sentence, it predicts the next *market state* in a time series.
- **Self-Attention**: The LLM layers allow the model to "pay attention" to historical macroeconomic events from years ago if they resemble current market conditions.
- **Function**: It acts as the central reasoning engine, synthesizing the multi-asset graph data over time to predict price direction, volatility, and cross-asset impacts across the entire market ecosystem.

## Total Parameters Used
The system is built on a massive scale to handle the complexity and noise of global markets:
- **Graph Embedding Layers**: ~150 Million Parameters
- **LLM/Transformer Brain (24 Layers, 16 Heads)**: ~1.8 Billion Parameters
- **Prediction Heads (Multi-Asset Output)**: ~50 Million Parameters
- **Total Parameters**: **~2.0 Billion Parameters**

## What It Predicts

By processing the entire market graph simultaneously, the model outputs coordinated predictions across three major asset classes:
1. **Stock Market**: Predicts broader index movements (S&P 500, NASDAQ) and individual sector rotations by analyzing global risk appetite.
2. **Forex**: Predicts major and minor currency pair movements (e.g., EUR/USD, GBP/JPY) by observing capital flows shifting between global economies.
3. **Crypto**: Predicts Bitcoin, Ethereum, and broader crypto trends by tracking liquidity dynamics and how traditional market shifts bleed into digital assets.

## Project Structure
- `data/`: Ingestion pipelines for live Stock, Forex, and Crypto feeds.
- `src/graph_builder.py`: Constructs the dynamic correlation matrix for the global asset graph.
- `src/llm_engine.py`: The core Transformer layers (The Main Brain).
- `src/inference.py`: Real-time prediction pipeline outputting probabilities for all tracked assets.

## Honest Expectations
While traditional models look at single assets (like only XAUUSD), this LLM-Graph architecture understands *macro context*. However, financial markets remain highly stochastic. The 2-Billion parameter brain provides a statistical edge and a risk-adjusted probability matrix, not a crystal ball. Always use proper risk management.
