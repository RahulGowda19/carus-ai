# XAUUSD Neural Network Prediction Model

A deep learning model for Gold (XAUUSD) price direction prediction using a CNN-LSTM Hybrid architecture.

## Architecture
- **CNN Layers**: Detect candlestick micro-patterns.
- **LSTM Layers**: Capture temporal dependencies across 60 candles.
- **Output**: 3-class classification (UP, DOWN, SIDEWAYS).

## Project Structure
- `data/`: Raw OHLCV data.
- `processed_data/`: Sequences, labels, and scaler.
- `src/`:
    - `data_pipeline.py`: Fetches data from `yfinance`.
    - `features.py`: Adds 30+ technical indicators.
    - `preprocessing.py`: Labels data and creates sequences.
    - `model.py`: CNN-LSTM Hybrid architecture definition.
    - `train.py`: Model training with class balancing.
    - `evaluate.py`: Performance metrics and plots.
    - `inference.py`: Real-time prediction pipeline.
- `models/`: Saved `.keras` models.
- `results/`: Metrics, confusion matrix, and training plots.

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install yfinance pandas ta scikit-learn joblib tensorflow matplotlib seaborn
   ```

2. **Run Full Pipeline**:
   ```bash
   python src/data_pipeline.py
   python src/features.py
   python src/preprocessing.py
   python src/train.py
   python src/evaluate.py
   ```

3. **Run Inference**:
   ```bash
   python src/inference.py          # continuous, every 5 min
   python src/inference.py --once   # single forecast and exit
   ```

## Honest expectations

Hourly gold direction is dominated by noise. This model outputs a
**calibrated probability** over DOWN/SIDEWAYS/UP for the next 1h candle —
not a guarantee. On the held-out test set it scores ~46% accuracy on a
balanced 3-class problem (no-skill = 33%); most hours it correctly says
"SIDEWAYS / no clear edge". All features are stationary (ratios/distances,
not raw price), which is why it keeps working as gold's price level drifts
far above the training era. Always check `results/metrics.json` before
risking money. Not financial advice.
