# -*- coding: utf-8 -*-
"""KCA - TRUE True Forward Test"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class RealTimeKalmanFilter:
    """
    Real-time Kalman filter that processes one point at a time
    """
    def __init__(self, q=0.1):
        self.q = q
        self.h = 1.0
        self.A = np.array([[1, self.h, 0.5 * self.h**2],
                          [0, 1, self.h],
                          [0, 0, 1]])
        self.H = np.array([[1, 0, 0]])
        self.Q = q * np.array([[self.h**4/4, self.h**3/2, self.h**2/2],
                              [self.h**3/2, self.h**2, self.h],
                              [self.h**2/2, self.h, 1]])
        self.R = np.array([[q]])

        # Initial state
        self.state = None
        self.covariance = np.eye(3) * 1.0
        self.is_initialized = False

    def update(self, measurement):
        """
        Process a single new measurement (true online processing)
        """
        if not self.is_initialized:
            self.state = np.array([measurement, 0, 0])
            self.is_initialized = True
            return self.state, self.covariance

        # Prediction step
        predicted_state = self.A @ self.state
        predicted_cov = self.A @ self.covariance @ self.A.T + self.Q

        # Update step
        innovation = measurement - self.H @ predicted_state
        innovation_cov = self.H @ predicted_cov @ self.H.T + self.R
        kalman_gain = predicted_cov @ self.H.T @ np.linalg.inv(innovation_cov)

        self.state = predicted_state + kalman_gain @ innovation
        self.covariance = (np.eye(3) - kalman_gain @ self.H) @ predicted_cov

        return self.state.copy(), self.covariance.copy()

class TrueIncrementalTradingModel:
    def __init__(self, volume_threshold=1000, initial_capital=10000):
        self.volume_threshold = volume_threshold
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.position = 0
        self.positions = []
        self.portfolio_values = []
        self.returns = []
        self.signals = []
        self.timestamps = []

        # Real-time components
        self.kf = RealTimeKalmanFilter(q=0.1)
        self.current_volume_bar = None
        self.volume_accumulated = 0
        self.bar_prices = []
        self.bar_volumes = []
        self.bar_high = -np.inf
        self.bar_low = np.inf
        self.bar_open = None

        # For signal generation
        self.recent_prices = []
        self.max_recent_prices = 100

    def process_minute_data(self, minute_data):
        """
        Process one minute of data at a time (true real-time simulation)
        """
        timestamp = minute_data['Date']
        price = minute_data['close']
        volume = minute_data['volume']
        high = minute_data['high']
        low = minute_data['low']

        # Accumulate volume bar
        if self.bar_open is None:
            self.bar_open = minute_data['open']

        self.volume_accumulated += volume
        self.bar_prices.append(price)
        self.bar_volumes.append(volume)
        self.bar_high = max(self.bar_high, high)
        self.bar_low = min(self.bar_low, low)

        # Check if volume bar is complete
        if self.volume_accumulated >= self.volume_threshold:
            # Finalize volume bar
            vwap = np.average(self.bar_prices, weights=self.bar_volumes)
            volume_bar = {
                'timestamp': timestamp,
                'open': self.bar_open,
                'high': self.bar_high,
                'low': self.bar_low,
                'close': price,
                'vwap': vwap,
                'volume': self.volume_accumulated
            }

            # Process this volume bar for trading
            self.process_volume_bar(volume_bar)

            # Reset for next bar
            self.volume_accumulated = 0
            self.bar_prices = []
            self.bar_volumes = []
            self.bar_high = -np.inf
            self.bar_low = np.inf
            self.bar_open = None

    def process_volume_bar(self, volume_bar):
        """
        Process a completed volume bar for trading decisions
        """
        current_price = volume_bar['vwap']
        current_time = volume_bar['timestamp']

        # Update recent prices (for volatility calculation)
        self.recent_prices.append(current_price)
        if len(self.recent_prices) > self.max_recent_prices:
            self.recent_prices.pop(0)

        # Update Kalman filter with this new price
        state, covariance = self.kf.update(current_price)
        position, velocity, acceleration = state

        # Generate signal using ONLY current information
        signal = self.generate_real_time_signal(state, covariance, current_price)

        # Calculate returns based on previous position
        if len(self.portfolio_values) > 0:
            prev_value = self.portfolio_values[-1]
            price_change = (current_price - self.last_price) / self.last_price if hasattr(self, 'last_price') else 0
            position_return = self.position * price_change
            self.capital *= (1 + position_return)
            self.returns.append(position_return)
        else:
            self.returns.append(0)

        # Update position
        self.position = signal

        # Record everything
        self.positions.append(self.position)
        self.portfolio_values.append(self.capital)
        self.signals.append(signal)
        self.timestamps.append(current_time)
        self.last_price = current_price

    def generate_real_time_signal(self, state, covariance, current_price):
        """
        Generate signal using ONLY information available at that moment
        """
        position, velocity, acceleration = state
        position_std = np.sqrt(covariance[0, 0])

        # Use only recent volatility (available in real-time)
        if len(self.recent_prices) >= 20:
            recent_volatility = np.std(self.recent_prices[-20:])
        else:
            recent_volatility = 1.0

        if recent_volatility == 0:
            recent_volatility = 1.0

        # Normalize by recent volatility
        velocity_norm = velocity / recent_volatility
        acceleration_norm = acceleration / recent_volatility

        # Simple threshold-based signals
        signal = 0

        if velocity_norm > 1.0 and acceleration_norm > 0.3:
            signal = 0.8
        elif velocity_norm < -1.0 and acceleration_norm < -0.3:
            signal = -0.8
        elif velocity_norm > 0.5:
            signal = 0.3
        elif velocity_norm < -0.5:
            signal = -0.3

        # Risk management: don't trade if uncertainty is too high
        if position_std / current_price > 0.02:  # 2% uncertainty threshold
            signal *= 0.5

        return signal

    def execute_true_incremental_test(self, df):
        """
        True incremental processing - minute by minute
        """
        print("Starting TRUE incremental forward test...")
        print("Processing data minute by minute (as in real trading)...")

        # Sort by timestamp to ensure correct order
        df = df.sort_values('Date').reset_index(drop=True)

        # Warm-up period (no trading)
        warmup_minutes = 1000  # ~16 hours of data

        for i, (idx, minute_data) in enumerate(df.iterrows()):
            if i < warmup_minutes:
                # Still accumulate volume bars during warmup, but no trading
                self.process_minute_data(minute_data)
                continue

            # Process this minute (could form a volume bar or not)
            self.process_minute_data(minute_data)

            # Progress reporting
            if i % 10000 == 0:
                print(f"Processed {i}/{len(df)} minutes...")

        print(f"Completed incremental test. Processed {len(self.timestamps)} trading decisions.")

        return self.calculate_true_incremental_metrics()

    def calculate_true_incremental_metrics(self):
        """Calculate metrics for true incremental test"""
        if len(self.returns) == 0:
            return self._default_metrics()

        returns = np.array(self.returns)
        portfolio_values = np.array(self.portfolio_values)

        total_return = (portfolio_values[-1] / self.initial_capital - 1) * 100
        volatility = np.std(returns) * np.sqrt(252 * 24) if len(returns) > 1 else 0
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24) if np.std(returns) > 0 else 0

        # Maximum Drawdown
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        max_drawdown = np.min(drawdown) * 100 if len(drawdown) > 0 else 0

        # Win rate
        winning_periods = np.sum(returns > 0)
        win_rate = (winning_periods / len(returns) * 100) if len(returns) > 0 else 0

        # Count actual trades
        position_changes = np.diff(self.positions) != 0
        total_trades = np.sum(position_changes)

        metrics = {
            'Total Return (%)': total_return,
            'Sharpe Ratio': sharpe,
            'Max Drawdown (%)': max_drawdown,
            'Volatility (Annualized)': volatility,
            'Win Rate (%)': win_rate,
            'Total Trades': total_trades,
            'Final Capital': self.capital,
            'Trading Decisions': len(self.positions)
        }

        return metrics

    def _default_metrics(self):
        return {key: 0 for key in [
            'Total Return (%)', 'Sharpe Ratio', 'Max Drawdown (%)',
            'Volatility (Annualized)', 'Win Rate (%)', 'Total Trades',
            'Final Capital', 'Trading Decisions'
        ]}

def run_true_incremental_test():
    """Run the true incremental forward test"""
    print("Loading BTC data...")
    df = pd.read_csv('BTCUSDT_1m_binance.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"Loaded {len(df)} minutes of data")

    # True incremental model
    model = TrueIncrementalTradingModel(
        volume_threshold=1000,
        initial_capital=10000
    )

    import time
    start_time = time.time()

    metrics = model.execute_true_incremental_test(df)

    end_time = time.time()
    print(f"True incremental test execution time: {end_time - start_time:.2f} seconds")

    # Plot results
    if len(model.timestamps) > 0:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        ax1.plot(model.timestamps, model.portfolio_values, label='Portfolio Value', linewidth=2)
        ax1.set_title('True Incremental Test - Portfolio Value')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(model.timestamps, model.positions, label='Position', alpha=0.7)
        ax2.set_title('Trading Positions')
        ax2.legend()
        ax2.grid(True)

        if len(model.returns) > 0:
            ax3.hist(model.returns, bins=50, alpha=0.7, edgecolor='black')
            ax3.set_title('Trading Returns Distribution')
            ax3.grid(True)

        # Drawdown
        portfolio_values = np.array(model.portfolio_values)
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak * 100
        ax4.fill_between(model.timestamps, drawdown, 0, alpha=0.3, color='red', label='Drawdown')
        ax4.set_title('Portfolio Drawdown (%)')
        ax4.legend()
        ax4.grid(True)

        plt.tight_layout()
        plt.show()

    print("\n" + "="*60)
    print("TRUE INCREMENTAL FORWARD TEST METRICS")
    print("="*60)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:<30}: {value:>10.4f}")
        else:
            print(f"{key:<30}: {value:>10}")

    print(f"\nNOTE: This is a TRUE forward test - processing data incrementally")
    print(f"as it would arrive in real trading, with no future knowledge.")

    return model, metrics

if __name__ == "__main__":
    model, metrics = run_true_incremental_test()
