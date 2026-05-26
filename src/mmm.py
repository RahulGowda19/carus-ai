import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Generate synthetic noisy financial data
np.random.seed(42)
time_steps = 200

# Create an underlying true upward trend
true_trend = np.linspace(50, 150, time_steps)

# Add random daily market noise
market_noise = np.random.normal(0, 5, time_steps)
noisy_price = true_trend + market_noise

# Create a Pandas DataFrame
df = pd.DataFrame({"Actual_Price": noisy_price})

# 2. Apply Noise Reduction Techniques
# Simple Moving Average (SMA) over a 10-day window
df["SMA_10"] = df["Actual_Price"].rolling(window=10).mean()

# Exponential Moving Average (EMA) over a 10-day window
df["EMA_10"] = df["Actual_Price"].ewm(span=10, adjust=False).mean()

# 3. Visualize the Results
plt.figure(figsize=(12, 6))
plt.plot(df["Actual_Price"], label="Noisy Market Price", color="gray", alpha=0.5, linestyle="--")
plt.plot(df["SMA_10"], label="10-Day Simple Moving Average", color="blue", linewidth=2)
plt.plot(df["EMA_10"], label="10-Day Exponential Moving Average", color="red", linewidth=2)

plt.title("Financial Noise Reduction Using Moving Averages")
plt.xlabel("Trading Days")
plt.ylabel("Asset Price ($)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.show()

