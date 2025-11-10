# -*- coding: utf-8 -*-
"""KCA - Dual Model System (Long & Short Specialists)"""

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

class SpecialistModel:
    """
    Specialist model for either long or short trading
    """
    def __init__(self, model_type='long', q=0.1, velocity_threshold=0.5,
                 acceleration_threshold=0.2, risk_factor=0.02):
        self.model_type = model_type  # 'long' or 'short'
        self.kf = RealTimeKalmanFilter(q=q)
        self.velocity_threshold = velocity_threshold
        self.acceleration_threshold = acceleration_threshold
        self.risk_factor = risk_factor
        self.recent_prices = []
        self.max_recent_prices = 100
        self.performance_history = []  # Track recent performance
        self.max_performance_history = 50

    def update(self, price):
        """Update model with new price"""
        self.recent_prices.append(price)
        if len(self.recent_prices) > self.max_recent_prices:
            self.recent_prices.pop(0)

        state, covariance = self.kf.update(price)
        return state, covariance

    def generate_signal(self, state, covariance, current_price):
        """Generate specialist signal based on model type"""
        position, velocity, acceleration = state
        position_std = np.sqrt(covariance[0, 0])

        # Calculate recent volatility
        if len(self.recent_prices) >= 20:
            recent_volatility = np.std(self.recent_prices[-20:])
        else:
            recent_volatility = 1.0

        if recent_volatility == 0:
            recent_volatility = 1.0

        # Normalize by recent volatility
        velocity_norm = velocity / recent_volatility
        acceleration_norm = acceleration / recent_volatility

        signal = 0.0
        confidence = 0.0

        if self.model_type == 'long':
            # Long specialist - looks for bullish conditions
            if velocity_norm > self.velocity_threshold and acceleration_norm > self.acceleration_threshold:
                signal = 1.0
                confidence = min(1.0, (velocity_norm - self.velocity_threshold) * 0.5)

            # Secondary long signals
            elif velocity_norm > self.velocity_threshold * 0.7:
                signal = 0.5
                confidence = 0.3

            # Mean reversion long (oversold bounce)
            elif velocity_norm < -self.velocity_threshold and acceleration_norm > 0:
                signal = 0.3
                confidence = 0.2

        else:  # short model
            # Short specialist - looks for bearish conditions
            if velocity_norm < -self.velocity_threshold and acceleration_norm < -self.acceleration_threshold:
                signal = -1.0
                confidence = min(1.0, (-velocity_norm - self.velocity_threshold) * 0.5)

            # Secondary short signals
            elif velocity_norm < -self.velocity_threshold * 0.7:
                signal = -0.5
                confidence = 0.3

            # Mean reversion short (overbought pullback)
            elif velocity_norm > self.velocity_threshold and acceleration_norm < 0:
                signal = -0.3
                confidence = 0.2

        # Risk adjustment based on uncertainty
        uncertainty_penalty = max(0, 1 - (position_std / current_price) / self.risk_factor)
        signal *= uncertainty_penalty
        confidence *= uncertainty_penalty

        return signal, confidence

    def update_performance(self, returns):
        """Update performance history for model weighting"""
        self.performance_history.append(returns)
        if len(self.performance_history) > self.max_performance_history:
            self.performance_history.pop(0)

    def get_performance_score(self):
        """Calculate recent performance score for weighting"""
        if not self.performance_history:
            return 1.0  # Neutral weight if no history

        # Use Sharpe-like score (mean/std of returns)
        returns = np.array(self.performance_history)
        if np.std(returns) > 0:
            score = np.mean(returns) / np.std(returns)
        else:
            score = np.mean(returns) * 10  # Amplify if no variance

        # Convert to 0-1 scale with positive bias
        return max(0.1, min(2.0, 1.0 + score))

class DualModelTradingSystem:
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
        self.model_contributions = []

        # Create specialist models with different parameters
        self.long_model = SpecialistModel(
            model_type='long',
            q=0.05,  # Smoother for long-term trends
            velocity_threshold=0.6,
            acceleration_threshold=0.25,
            risk_factor=0.015
        )

        self.short_model = SpecialistModel(
            model_type='short',
            q=0.15,  # More responsive for short-term moves
            velocity_threshold=0.8,  # Higher threshold for shorts (more conservative)
            acceleration_threshold=0.3,
            risk_factor=0.025
        )

        # Real-time components
        self.current_volume_bar = None
        self.volume_accumulated = 0
        self.bar_prices = []
        self.bar_volumes = []
        self.bar_high = -np.inf
        self.bar_low = np.inf
        self.bar_open = None
        self.last_price = None

        # Model combination parameters
        self.long_weight = 0.5
        self.short_weight = 0.5
        self.adaptive_weighting = True
        self.weight_smoothing = 0.95  # How quickly to adjust weights

    def process_minute_data(self, minute_data):
        """
        Process one minute of data at a time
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

    def combine_model_signals(self, long_signal, long_confidence, short_signal, short_confidence):
        """
        Intelligently combine signals from both specialist models
        """
        # Calculate adaptive weights based on recent performance
        if self.adaptive_weighting and len(self.returns) > 10:
            long_perf = self.long_model.get_performance_score()
            short_perf = self.short_model.get_performance_score()
            total_perf = long_perf + short_perf

            if total_perf > 0:
                new_long_weight = long_perf / total_perf
                new_short_weight = short_perf / total_perf

                # Smooth weight changes to avoid jitter
                self.long_weight = (self.weight_smoothing * self.long_weight +
                                  (1 - self.weight_smoothing) * new_long_weight)
                self.short_weight = (self.weight_smoothing * self.short_weight +
                                   (1 - self.weight_smoothing) * new_short_weight)

        # Apply confidence to signals
        weighted_long = long_signal * long_confidence * self.long_weight
        weighted_short = short_signal * short_confidence * self.short_weight

        # Combine signals (they can offset each other)
        combined_signal = weighted_long + weighted_short

        # Normalize to reasonable range
        combined_signal = max(-1.0, min(1.0, combined_signal))

        # Record model contributions
        self.model_contributions.append({
            'long_signal': long_signal,
            'long_confidence': long_confidence,
            'long_weight': self.long_weight,
            'short_signal': short_signal,
            'short_confidence': short_confidence,
            'short_weight': self.short_weight,
            'combined_signal': combined_signal
        })

        return combined_signal

    def process_volume_bar(self, volume_bar):
        """
        Process a completed volume bar using both models
        """
        current_price = volume_bar['vwap']
        current_time = volume_bar['timestamp']

        # Update both models with current price
        long_state, long_covariance = self.long_model.update(current_price)
        short_state, short_covariance = self.short_model.update(current_price)

        # Get signals from both specialists
        long_signal, long_confidence = self.long_model.generate_signal(
            long_state, long_covariance, current_price
        )

        short_signal, short_confidence = self.short_model.generate_signal(
            short_state, short_covariance, current_price
        )

        # Combine signals intelligently
        combined_signal = self.combine_model_signals(
            long_signal, long_confidence, short_signal, short_confidence
        )

        # Calculate returns based on previous position
        if self.last_price is not None and len(self.portfolio_values) > 0:
            price_change_pct = (current_price - self.last_price) / self.last_price
            position_return = self.position * price_change_pct
            self.capital *= (1 + position_return)
            self.returns.append(position_return)

            # Update model performance (assign returns based on their contribution)
            if len(self.model_contributions) > 0:
                last_contrib = self.model_contributions[-1]
                long_contrib = abs(last_contrib['long_signal'] * last_contrib['long_weight'])
                short_contrib = abs(last_contrib['short_signal'] * last_contrib['short_weight'])
                total_contrib = long_contrib + short_contrib

                if total_contrib > 0:
                    # Assign returns proportionally to each model's contribution
                    long_return = position_return * (long_contrib / total_contrib)
                    short_return = position_return * (short_contrib / total_contrib)
                    self.long_model.update_performance(long_return)
                    self.short_model.update_performance(short_return)
        else:
            self.returns.append(0)

        # Update position (with some hysteresis to reduce overtrading)
        target_position = combined_signal
        position_change = abs(target_position - self.position)

        if position_change > 0.3:  # Only change if significant
            self.position = 0.7 * self.position + 0.3 * target_position  # Smooth transition
        else:
            self.position = target_position

        # Record everything
        self.positions.append(self.position)
        self.portfolio_values.append(self.capital)
        self.signals.append(combined_signal)
        self.timestamps.append(current_time)
        self.last_price = current_price

    def execute_dual_model_test(self, df):
        """
        Execute trading with dual specialist models
        """
        print("Starting DUAL MODEL incremental test...")
        print("Long Model: Trend-following, lower frequency")
        print("Short Model: Mean-reversion, higher frequency")
        print("Using adaptive weighting based on recent performance...")

        # Sort by timestamp
        df = df.sort_values('Date').reset_index(drop=True)

        # Warm-up period (no trading)
        warmup_minutes = 1000

        for i, (idx, minute_data) in enumerate(df.iterrows()):
            if i < warmup_minutes:
                # Still process data during warmup
                self.process_minute_data(minute_data)
                continue

            # Process this minute
            self.process_minute_data(minute_data)

            # Progress reporting
            if i % 10000 == 0:
                print(f"Processed {i}/{len(df)} minutes...")
                if len(self.model_contributions) > 0:
                    latest = self.model_contributions[-1]
                    print(f"  Current weights - Long: {self.long_weight:.3f}, Short: {self.short_weight:.3f}")

        print(f"Completed dual model test. Processed {len(self.timestamps)} trading decisions.")
        return self.calculate_dual_model_metrics()

    def calculate_dual_model_metrics(self):
        """Calculate comprehensive metrics for dual model system"""
        if len(self.returns) == 0:
            return self._default_metrics()

        returns = np.array(self.returns)
        portfolio_values = np.array(self.portfolio_values)

        # Basic metrics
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

        # Model performance analysis
        long_perf = self.long_model.get_performance_score()
        short_perf = self.short_model.get_performance_score()

        # Final weight analysis
        final_long_weight = self.long_weight
        final_short_weight = self.short_weight

        metrics = {
            'Total Return (%)': total_return,
            'Sharpe Ratio': sharpe,
            'Max Drawdown (%)': max_drawdown,
            'Volatility (Annualized)': volatility,
            'Win Rate (%)': win_rate,
            'Total Trades': total_trades,
            'Final Capital': self.capital,
            'Long Model Score': long_perf,
            'Short Model Score': short_perf,
            'Final Long Weight': final_long_weight,
            'Final Short Weight': final_short_weight,
            'Trading Decisions': len(self.positions)
        }

        return metrics

    def _default_metrics(self):
        return {key: 0 for key in [
            'Total Return (%)', 'Sharpe Ratio', 'Max Drawdown (%)',
            'Volatility (Annualized)', 'Win Rate (%)', 'Total Trades',
            'Final Capital', 'Long Model Score', 'Short Model Score',
            'Final Long Weight', 'Final Short Weight', 'Trading Decisions'
        ]}

    def plot_model_analysis(self):
        """Create detailed analysis plots for both models"""
        if len(self.timestamps) == 0:
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # Plot 1: Portfolio Value
        ax1.plot(self.timestamps, self.portfolio_values, label='Portfolio Value', linewidth=2)
        ax1.set_title('Dual Model System - Portfolio Value')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True)

        # Plot 2: Positions and Model Contributions
        positions = np.array(self.positions)
        ax2.plot(self.timestamps, positions, label='Combined Position', linewidth=2, color='black')

        # Plot long and short contributions
        if self.model_contributions:
            long_contrib = [c['long_signal'] * c['long_weight'] for c in self.model_contributions]
            short_contrib = [c['short_signal'] * c['short_weight'] for c in self.model_contributions]

            ax2.plot(self.timestamps, long_contrib, label='Long Model Contribution', alpha=0.7)
            ax2.plot(self.timestamps, short_contrib, label='Short Model Contribution', alpha=0.7)

        ax2.set_title('Trading Positions and Model Contributions')
        ax2.set_ylabel('Position Size')
        ax2.legend()
        ax2.grid(True)

        # Plot 3: Model Weights Over Time
        if self.model_contributions:
            long_weights = [c['long_weight'] for c in self.model_contributions]
            short_weights = [c['short_weight'] for c in self.model_contributions]

            ax3.plot(self.timestamps, long_weights, label='Long Model Weight', linewidth=2)
            ax3.plot(self.timestamps, short_weights, label='Short Model Weight', linewidth=2)
            ax3.set_title('Adaptive Model Weights Over Time')
            ax3.set_ylabel('Weight')
            ax3.legend()
            ax3.grid(True)

        # Plot 4: Returns Distribution
        if len(self.returns) > 0:
            ax4.hist(self.returns, bins=50, alpha=0.7, edgecolor='black')
            ax4.set_title('Returns Distribution')
            ax4.set_xlabel('Returns')
            ax4.set_ylabel('Frequency')
            ax4.grid(True)

        plt.tight_layout()
        plt.show()

def run_dual_model_system():
    """Run the dual specialist model system"""
    print("Loading BTC data...")
    df = pd.read_csv('BTCUSDT_2025.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"Loaded {len(df)} minutes of data")

    # Dual model system
    system = DualModelTradingSystem(
        volume_threshold=1000,
        initial_capital=10000
    )

    import time
    start_time = time.time()

    metrics = system.execute_dual_model_test(df)

    end_time = time.time()
    print(f"Dual model system execution time: {end_time - start_time:.2f} seconds")

    # Create detailed plots
    system.plot_model_analysis()

    # Print comprehensive metrics
    print("\n" + "="*60)
    print("DUAL SPECIALIST MODEL SYSTEM - PERFORMANCE METRICS")
    print("="*60)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:<25}: {value:>10.4f}")
        else:
            print(f"{key:<25}: {value:>10}")

    print("\n" + "="*60)
    print("MODEL ANALYSIS")
    print("="*60)
    print(f"Long Model Specialization: Trend-following, lower frequency")
    print(f"Short Model Specialization: Mean-reversion, higher frequency")
    print(f"Final Weight Distribution: Long {metrics['Final Long Weight']:.3f}, Short {metrics['Final Short Weight']:.3f}")
    print(f"Model Performance Scores: Long {metrics['Long Model Score']:.3f}, Short {metrics['Short Model Score']:.3f}")

    return system, metrics

if __name__ == "__main__":
    system, metrics = run_dual_model_system()
