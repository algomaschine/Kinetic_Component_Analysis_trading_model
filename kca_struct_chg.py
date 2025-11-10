# =============================================================================
# COMPLETE KCA FACTORY WITH STRUCTURAL CHANGE DETECTION
# =============================================================================
# IMPORTS
print("Importing required packages...")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
from pykalman import KalmanFilter
from scipy import stats
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import json
from sklearn.model_selection import ParameterGrid
import traceback
import ast
import os
import pickle
import time
import psutil
from tqdm import tqdm
import html
import webbrowser
from pathlib import Path

# Set matplotlib backend
import matplotlib
matplotlib.use('Agg')
warnings.filterwarnings('ignore')

# =============================================================================
# LOCAL DIRECTORY SETUP
# =============================================================================
def setup_local_environment():
    """Set up local directories for results"""
    RESULTS_DIR = os.path.join(os.getcwd(), "kca_results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    subdirs = ['charts', 'reports', 'data', 'models']
    for subdir in subdirs:
        os.makedirs(os.path.join(RESULTS_DIR, subdir), exist_ok=True)

    print(f"Results will be saved to: {RESULTS_DIR}")
    return RESULTS_DIR

RESULTS_DIR = setup_local_environment()

# =============================================================================
# SYSTEM OPTIMIZATION FUNCTIONS
# =============================================================================
def get_optimal_worker_count():
    """Get optimal number of workers based on available CPUs and memory"""
    cpu_count = os.cpu_count()
    available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)

    if cpu_count:
        optimal_workers = min(cpu_count - 1, 6)
    else:
        optimal_workers = 4

    if available_memory_gb < 4:
        optimal_workers = min(optimal_workers, 2)
    elif available_memory_gb < 8:
        optimal_workers = min(optimal_workers, 4)

    print(f"CPU cores detected: {cpu_count}")
    print(f"Available memory: {available_memory_gb:.1f} GB")
    print(f"Using {optimal_workers} workers for parallel processing")

    return optimal_workers

# =============================================================================
# CORE KCA IMPLEMENTATION
# =============================================================================
def fitKCA(t, z, q=0.0001, fwd=0, h=None):
    """Kinetic Component Analysis - Fixed version without EM recursion"""
    try:
        if h is None:
            h = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 1

        A = np.array([[1, h, 0.5 * h**2],
                      [0, 1, h],
                      [0, 0, 1]])

        Q = q * np.eye(A.shape[0])
        H = np.array([[1, 0, 0]])

        kf = KalmanFilter(
            transition_matrices=A,
            observation_matrices=H,
            transition_covariance=Q,
            observation_covariance=np.array([[1e-4]]),
            initial_state_mean=[z[0], 0, 0],
            initial_state_covariance=np.eye(3) * 1.0
        )

        x_mean, x_covar = kf.filter(z)

        if fwd > 0:
            for _ in range(fwd):
                x_mean_, x_covar_ = kf.filter_update(
                    filtered_state_mean=x_mean[-1],
                    filtered_state_covariance=x_covar[-1]
                )
                x_mean = np.append(x_mean, [x_mean_], axis=0)
                x_covar_new = np.expand_dims(x_covar_, axis=0)
                x_covar = np.append(x_covar, x_covar_new, axis=0)

        x_std = np.sqrt(np.abs(x_covar[:, 0, 0])).reshape(-1, 1)
        for i in range(1, x_covar.shape[1]):
            x_std_ = np.sqrt(np.abs(x_covar[:, i, i]))
            x_std = np.append(x_std, x_std_.reshape(-1, 1), axis=1)

        return x_mean, x_std, x_covar

    except Exception as e:
        print(f"KCA fitting error: {str(e)}")
        x_mean = np.zeros((len(z), 3))
        x_mean[:, 0] = z
        x_std = np.ones((len(z), 3)) * 0.1
        x_covar = np.zeros((len(z), 3, 3))
        return x_mean, x_std, x_covar

# =============================================================================
# DATA PROCESSING
# =============================================================================
def create_volume_bars(df, volume_threshold=500, price_column='close', volume_column='volume'):
    """Convert 1min data to volume bars using VWAP"""
    bars = []
    current_volume = 0
    current_high = -np.inf
    current_low = np.inf
    current_prices = []
    current_volumes = []
    current_timestamps = []

    for idx, row in df.iterrows():
        current_volume += row[volume_column]
        current_high = max(current_high, row['high'])
        current_low = min(current_low, row['low'])
        current_prices.append(row[price_column])
        current_volumes.append(row[volume_column])
        current_timestamps.append(row['Date'])

        if current_volume >= volume_threshold:
            vwap = np.average(current_prices, weights=current_volumes)
            bars.append({
                'timestamp': current_timestamps[-1],
                'open': current_prices[0],
                'high': current_high,
                'low': current_low,
                'close': current_prices[-1],
                'vwap': vwap,
                'volume': current_volume,
                'n_ticks': len(current_prices)
            })
            current_volume = 0
            current_high = -np.inf
            current_low = np.inf
            current_prices = []
            current_volumes = []
            current_timestamps = []

    if current_volume > 0:
        vwap = np.average(current_prices, weights=current_volumes)
        bars.append({
            'timestamp': current_timestamps[-1],
            'open': current_prices[0],
            'high': current_high,
            'low': current_low,
            'close': current_prices[-1],
            'vwap': vwap,
            'volume': current_volume,
            'n_ticks': len(current_prices)
        })

    return pd.DataFrame(bars)

# =============================================================================
# STRUCTURAL CHANGE DETECTION
# =============================================================================
class StructuralChangeDetector:
    """IMPROVED: Detects structural changes using magic indicator with better stability"""
    def __init__(self, window_size=100, change_threshold=2.0, min_observations=50, max_history=1000):
        self.window_size = window_size
        self.change_threshold = change_threshold
        self.min_observations = min_observations
        self.max_history = max_history

        self.price_history = []
        self.magic_history = []
        self.change_points = []
        self.current_regime_id = 0
        self.regime_start_idx = 0

    def update(self, current_price):
        """IMPROVED: More robust change detection with smoothing"""
        self.price_history.append(current_price)

        # Maintain history size
        if len(self.price_history) > self.max_history:
            self.price_history = self.price_history[-self.max_history:]
            self.magic_history = self.magic_history[-self.max_history:]

        # Need minimum observations to calculate meaningful statistics
        if len(self.price_history) < self.min_observations:
            return False, 0.0, 0.0

        # Use a sliding window for magic calculation
        window_start = max(0, len(self.price_history) - self.window_size)
        recent_prices = self.price_history[window_start:]

        if len(recent_prices) < 10:
            return False, 0.0, 0.0

        mean_price = np.mean(recent_prices)
        std_price = np.std(recent_prices)

        if mean_price == 0 or np.isnan(mean_price) or np.isinf(mean_price):
            return False, 0.0, 0.0

        current_magic = (std_price ** 2) / mean_price

        # Handle extreme values
        if np.isnan(current_magic) or np.isinf(current_magic):
            return False, 0.0, 0.0

        self.magic_history.append(current_magic)

        # Need enough magic history for change detection
        if len(self.magic_history) < self.window_size:
            return False, 0.0, current_magic

        # Use a stable reference window (avoid using the most recent data)
        ref_window_size = min(self.window_size, len(self.magic_history) // 2)
        if ref_window_size < 10:
            return False, 0.0, current_magic

        lookback_start = len(self.magic_history) - ref_window_size * 2
        if lookback_start < 0:
            return False, 0.0, current_magic

        lookback_magic = self.magic_history[lookback_start:lookback_start + ref_window_size]

        if len(lookback_magic) < 10:
            return False, 0.0, current_magic

        magic_mean = np.mean(lookback_magic)
        magic_std = np.std(lookback_magic)

        if magic_std == 0:
            return False, 0.0, current_magic

        z_score = abs(current_magic - magic_mean) / magic_std

        # Only detect change if we have significant deviation
        change_detected = z_score > self.change_threshold

        # Additional filter: require magic value to be above a minimum threshold
        # This prevents detecting changes during very low volatility periods
        min_magic_threshold = 0.1  # Adjust based on your asset's typical volatility
        meaningful_change = current_magic > min_magic_threshold

        change_detected = change_detected and meaningful_change

        if change_detected:
            # Avoid multiple rapid fire detections
            if len(self.change_points) > 0:
                last_change = self.change_points[-1]
                time_since_last = len(self.price_history) - last_change['timestamp']
                if time_since_last < self.window_size // 2:  # Minimum time between changes
                    return False, z_score, current_magic

            self.change_points.append({
                'timestamp': len(self.price_history) - 1,
                'z_score': z_score,
                'magic_value': current_magic,
                'regime_id': self.current_regime_id
            })
            self.current_regime_id += 1
            self.regime_start_idx = len(self.price_history) - 1

        return change_detected, z_score, current_magic

# =============================================================================
# TRADING COMPONENTS
# =============================================================================
class KCASignalGenerator:
    def __init__(self, velocity_threshold=1.0, acceleration_threshold=0.5,
                 forecast_std_multiplier=1.0, weak_signal_threshold=0.3):
        self.velocity_threshold = velocity_threshold
        self.acceleration_threshold = acceleration_threshold
        self.forecast_std_multiplier = forecast_std_multiplier
        self.weak_signal_threshold = weak_signal_threshold

    def generate_signal(self, kca_result, current_price, forecast_horizon=5):
        current_position = kca_result[0][-1, 0]
        current_velocity = kca_result[0][-1, 1]
        current_acceleration = kca_result[0][-1, 2]
        position_std = kca_result[1][-1, 0]

        velocity_norm = current_velocity / position_std if position_std > 0 else 0
        acceleration_norm = current_acceleration / position_std if position_std > 0 else 0

        signal = 0

        if (velocity_norm > self.velocity_threshold and
            acceleration_norm > self.acceleration_threshold):
            signal = 1.0
        elif (velocity_norm > self.velocity_threshold and
              acceleration_norm < -self.acceleration_threshold):
            signal = -0.5
        elif (velocity_norm < -self.velocity_threshold and
              acceleration_norm < -self.acceleration_threshold):
            signal = -1.0
        elif (velocity_norm < -self.velocity_threshold and
              acceleration_norm > self.acceleration_threshold):
            signal = 0.5
        elif len(kca_result[0]) > forecast_horizon:
            forecast = kca_result[0][-forecast_horizon:, 0]
            forecast_mean = np.mean(forecast)

            if forecast_mean > current_price + self.forecast_std_multiplier * position_std:
                signal = self.weak_signal_threshold
            elif forecast_mean < current_price - self.forecast_std_multiplier * position_std:
                signal = -self.weak_signal_threshold

        return signal, current_velocity, current_acceleration, position_std

class RobustKCATradingModel:
    def __init__(self, volume_threshold=500, forecast_horizon=5, initial_capital=10000,
                 kca_q=0.0001, velocity_threshold=1.0, acceleration_threshold=0.5,
                 forecast_std_multiplier=1.0, weak_signal_threshold=0.3, min_bars=50):

        self.volume_threshold = volume_threshold
        self.forecast_horizon = forecast_horizon
        self.initial_capital = initial_capital
        self.kca_q = kca_q
        self.min_bars = min_bars

        self.signal_generator = KCASignalGenerator(
            velocity_threshold=velocity_threshold,
            acceleration_threshold=acceleration_threshold,
            forecast_std_multiplier=forecast_std_multiplier,
            weak_signal_threshold=weak_signal_threshold
        )

        self.reset_state()

    def reset_state(self):
        self.capital = self.initial_capital
        self.position = 0
        self.positions = []
        self.portfolio_values = []
        self.returns = []
        self.signals = []
        self.timestamps = []
        self.velocities = []
        self.accelerations = []
        self.uncertainties = []

    def execute_trading(self, df):
        self.reset_state()

        try:
            volume_bars = create_volume_bars(df, volume_threshold=self.volume_threshold)

            if len(volume_bars) < self.min_bars:
                return volume_bars

            prices = volume_bars['vwap'].values
            timestamps = volume_bars['timestamp'].values

            for i in range(self.min_bars, len(prices)):
                current_data = prices[:i+1]
                current_time = timestamps[i]
                current_price = prices[i]

                t = np.arange(len(current_data))
                kca_result = fitKCA(t, current_data, q=self.kca_q, fwd=self.forecast_horizon)

                signal, velocity, acceleration, uncertainty = self.signal_generator.generate_signal(
                    kca_result, current_price, self.forecast_horizon
                )

                if i > self.min_bars:
                    prev_price = prices[i-1]
                    price_change_pct = (current_price - prev_price) / prev_price
                    position_return = self.position * price_change_pct
                    self.capital *= (1 + position_return)
                    self.returns.append(position_return)

                self.position = signal
                self.positions.append(self.position)
                self.portfolio_values.append(self.capital)
                self.signals.append(signal)
                self.timestamps.append(current_time)
                self.velocities.append(velocity)
                self.accelerations.append(acceleration)
                self.uncertainties.append(uncertainty)

            return volume_bars

        except Exception as e:
            print(f"Trading execution error: {str(e)}")
            return pd.DataFrame()

class AdaptiveKCATradingModel(RobustKCATradingModel):
    def __init__(self, *args, **kwargs):
        change_params = {
            'change_window_size': kwargs.pop('change_window_size', 100),
            'change_threshold': kwargs.pop('change_threshold', 2.0),
            'min_post_change_observations': kwargs.pop('min_post_change_observations', 50),
            'model_reset_threshold': kwargs.pop('model_reset_threshold', 3.0)
        }

        super().__init__(*args, **kwargs)

        self.change_detector = StructuralChangeDetector(
            window_size=change_params['change_window_size'],
            change_threshold=change_params['change_threshold']
        )

        self.min_post_change_observations = change_params['min_post_change_observations']
        self.model_reset_threshold = change_params['model_reset_threshold']

        self.current_model_id = 0
        self.model_performances = {}
        self.post_change_data = []
        self.in_observation_period = False
        self.regime_changes = []
        self.regime_performance = {}

        print(f"🔄 Adaptive KCA Model Initialized (Model ID: {self.current_model_id})")

    def reset_state(self):
        self.capital = self.initial_capital
        self.position = 0
        self.positions = []
        self.portfolio_values = []
        self.returns = []
        self.signals = []
        self.timestamps = []
        self.velocities = []
        self.accelerations = []
        self.uncertainties = []

    def execute_trading(self, df):
        """Override to use adaptive trading"""
        return self.execute_adaptive_trading(df)

    def _build_new_model(self):
        """FIXED VERSION: Build new model using post-change data with proper error handling"""
        print(f"🔄 Building new model {self.current_model_id + 1}...")

        if len(self.post_change_data) < self.min_post_change_observations:
            print(f"❌ Insufficient data: {len(self.post_change_data)} < {self.min_post_change_observations}")
            return False

        try:
            # Convert collected data to proper DataFrame format
            new_data = pd.DataFrame(self.post_change_data)

            # Ensure we have the required columns for volume bars
            required_columns = ['timestamp', 'price', 'volume', 'high', 'low', 'open']
            if not all(col in new_data.columns for col in required_columns):
                print(f"❌ Missing required columns in new data")
                return False

            # Rename columns to match what create_volume_bars expects
            new_data_formatted = new_data.rename(columns={
                'price': 'close',
                'timestamp': 'Date'
            })

            # Add missing columns if needed
            if 'close' not in new_data_formatted.columns:
                new_data_formatted['close'] = new_data_formatted['price']

            conservative_grid = {
                'volume_threshold': [400, 600, 800],
                'forecast_horizon': [3, 5],
                'kca_q': [0.00005, 0.0001],
                'velocity_threshold': [0.8, 1.0],
                'acceleration_threshold': [0.3, 0.5],
                'forecast_std_multiplier': [1.0, 1.2],
                'weak_signal_threshold': [0.1, 0.2]
            }

            best_score = -np.inf
            best_params = None

            print(f"   Testing {len(list(ParameterGrid(conservative_grid)))} parameter combinations...")

            for i, params in enumerate(ParameterGrid(conservative_grid)):
                try:
                    test_model = RobustKCATradingModel(**params, min_bars=min(30, len(new_data_formatted) // 2))
                    test_bars = test_model.execute_trading(new_data_formatted)

                    if test_bars is not None and len(test_bars) > 0 and hasattr(test_model, 'returns') and len(test_model.returns) > 5:
                        sharpe = self._calculate_sharpe_ratio(test_model.returns)
                        if sharpe > best_score:
                            best_score = sharpe
                            best_params = params.copy()

                except Exception as e:
                    # Silently continue on individual parameter failures
                    continue

            if best_params and best_score > -np.inf:
                self._update_model_parameters(best_params)
                self.current_model_id += 1
                print(f"✅ New model {self.current_model_id} built successfully!")
                print(f"   Sharpe: {best_score:.4f}")
                print(f"   Parameters: {best_params}")
                self.reset_state()
                return True
            else:
                print("❌ Parameter optimization failed - no valid parameters found")
                return False

        except Exception as e:
            print(f"❌ Model rebuilding failed: {str(e)}")
            return False

    def execute_adaptive_trading(self, df):
        """FIXED VERSION: Execute trading with structural change detection"""
        self.reset_state()

        try:
            volume_bars = create_volume_bars(df, volume_threshold=self.volume_threshold)

            if len(volume_bars) < self.min_bars:
                print(f"❌ Not enough volume bars: {len(volume_bars)} < {self.min_bars}")
                return volume_bars

            prices = volume_bars['vwap'].values
            timestamps = volume_bars['timestamp'].values

            print(f"📊 Processing {len(prices)} volume bars...")

            for i in range(self.min_bars, len(prices)):
                current_price = prices[i]
                current_time = timestamps[i]

                # Detect structural changes
                change_detected, z_score, current_magic = self.change_detector.update(current_price)

                if change_detected and z_score > self.model_reset_threshold:
                    print(f"🚨 STRUCTURAL CHANGE DETECTED at {current_time}")
                    print(f"   Z-score: {z_score:.2f}, Magic: {current_magic:.6f}")
                    self._handle_structural_change(current_time, current_price, z_score)

                # If we're in observation period after change, collect data but don't trade
                if self.in_observation_period:
                    self.post_change_data.append({
                        'timestamp': current_time,
                        'price': current_price,
                        'volume': volume_bars.iloc[i]['volume'] if 'volume' in volume_bars.columns else 0,
                        'high': volume_bars.iloc[i]['high'] if 'high' in volume_bars.columns else current_price,
                        'low': volume_bars.iloc[i]['low'] if 'low' in volume_bars.columns else current_price,
                        'open': volume_bars.iloc[i]['open'] if 'open' in volume_bars.columns else current_price
                    })

                    # Check if we have enough data to build new model
                    if len(self.post_change_data) >= self.min_post_change_observations:
                        print(f"📊 Collected {len(self.post_change_data)} post-change observations")
                        success = self._build_new_model()
                        if success:
                            self.in_observation_period = False
                            self.post_change_data = []  # Clear collected data
                            print(f"✅ Resuming trading with new model {self.current_model_id}")
                        else:
                            print("❌ Failed to build new model, extending observation")
                            # Don't extend indefinitely - cap at reasonable limit
                            if self.min_post_change_observations < 200:
                                self.min_post_change_observations += 20

                    # Skip trading during observation
                    continue

                # Normal trading logic (no structural change detected or we're past observation)
                current_data = prices[:i+1]
                t = np.arange(len(current_data))

                try:
                    kca_result = fitKCA(t, current_data, q=self.kca_q, fwd=self.forecast_horizon)

                    signal, velocity, acceleration, uncertainty = self.signal_generator.generate_signal(
                        kca_result, current_price, self.forecast_horizon
                    )

                    # Update portfolio
                    if i > self.min_bars:
                        prev_price = prices[i-1]
                        price_change_pct = (current_price - prev_price) / prev_price
                        position_return = self.position * price_change_pct
                        self.capital *= (1 + position_return)
                        self.returns.append(position_return)

                    # Apply position with regime-aware sizing
                    regime_aware_signal = self._apply_regime_aware_position_sizing(signal, current_magic)
                    self.position = regime_aware_signal

                    self.positions.append(self.position)
                    self.portfolio_values.append(self.capital)
                    self.signals.append(signal)
                    self.timestamps.append(current_time)
                    self.velocities.append(velocity)
                    self.accelerations.append(acceleration)
                    self.uncertainties.append(uncertainty)

                except Exception as e:
                    print(f"⚠️  KCA fitting error at step {i}: {e}")
                    # Continue with neutral position
                    self.position = 0
                    self.positions.append(0)
                    self.portfolio_values.append(self.capital)
                    self.signals.append(0)
                    self.timestamps.append(current_time)
                    self.velocities.append(0)
                    self.accelerations.append(0)
                    self.uncertainties.append(1.0)

            # Final performance calculation
            if len(self.returns) > 0:
                self._calculate_regime_performance()
                print(f"✅ Trading completed: {len(self.returns)} trades, Final capital: ${self.capital:.2f}")
            else:
                print("❌ No trades executed")

            return volume_bars

        except Exception as e:
            print(f"❌ Adaptive trading execution error: {str(e)}")
            traceback.print_exc()
            return pd.DataFrame()

    def _handle_structural_change(self, timestamp, current_price, z_score):
        """Handle structural change by stopping trading and starting observation"""
        print(f"🛑 Stopping trading due to structural change")
        print(f"   Entering observation period to collect new regime data")

        # Close any open positions immediately
        self.position = 0
        self.in_observation_period = True
        self.post_change_data = []  # Reset data collection

        # Record the change point
        change_info = {
            'timestamp': timestamp,
            'price': current_price,
            'z_score': z_score,
            'old_model_id': self.current_model_id,
            'magic_value': self.change_detector.magic_history[-1] if self.change_detector.magic_history else 0
        }
        self.regime_changes.append(change_info)

        # Save performance of old model
        if len(self.returns) > 0:
            self.model_performances[self.current_model_id] = {
                'returns': self.returns.copy(),
                'sharpe': self._calculate_sharpe_ratio(self.returns),
                'duration': len(self.returns),
                'final_capital': self.capital
            }

    def _update_model_parameters(self, new_params):
        """Update model parameters with new optimized values"""
        self.volume_threshold = new_params.get('volume_threshold', self.volume_threshold)
        self.forecast_horizon = new_params.get('forecast_horizon', self.forecast_horizon)
        self.kca_q = new_params.get('kca_q', self.kca_q)
        self.velocity_threshold = new_params.get('velocity_threshold', self.velocity_threshold)
        self.acceleration_threshold = new_params.get('acceleration_threshold', self.acceleration_threshold)
        self.forecast_std_multiplier = new_params.get('forecast_std_multiplier', self.forecast_std_multiplier)
        self.weak_signal_threshold = new_params.get('weak_signal_threshold', self.weak_signal_threshold)

        # Update signal generator
        self.signal_generator = KCASignalGenerator(
            velocity_threshold=self.velocity_threshold,
            acceleration_threshold=self.acceleration_threshold,
            forecast_std_multiplier=self.forecast_std_multiplier,
            weak_signal_threshold=self.weak_signal_threshold
        )

    def _apply_regime_aware_position_sizing(self, signal, current_magic):
        """Apply regime-aware position sizing based on market stability"""
        # Reduce position size during high volatility regimes
        if current_magic > 10:  # High magic = high volatility relative to mean
            size_multiplier = 0.3
        elif current_magic > 5:
            size_multiplier = 0.6
        elif current_magic > 2:
            size_multiplier = 0.8
        else:
            size_multiplier = 1.0

        return signal * size_multiplier

    def _calculate_sharpe_ratio(self, returns):
        """Calculate Sharpe ratio from returns"""
        if len(returns) < 2:
            return 0
        return np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0

    def _calculate_regime_performance(self):
        """Calculate and store performance metrics for current regime"""
        if len(self.returns) == 0:
            return

        self.regime_performance[self.current_model_id] = {
            'sharpe': self._calculate_sharpe_ratio(self.returns),
            'total_return': (self.capital / self.initial_capital - 1) if self.initial_capital > 0 else 0,
            'max_drawdown': self._calculate_max_drawdown(self.portfolio_values) if self.portfolio_values else 0,
            'win_rate': np.mean(np.array(self.returns) > 0) if self.returns else 0,
            'volatility': np.std(self.returns) if self.returns else 0,
            'n_trades': len([p for p in self.positions if abs(p) > 0.1]),
            'regime_duration': len(self.returns)
        }

    def _calculate_max_drawdown(self, portfolio_values):
        """Calculate maximum drawdown from portfolio values"""
        if not portfolio_values:
            return 0
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        return np.min(drawdown)

    def get_performance_summary(self):
        """Get comprehensive performance summary across all regimes"""
        summary = {
            'total_models': self.current_model_id + 1,
            'regime_changes': len(self.regime_changes),
            'current_model_id': self.current_model_id,
            'current_capital': self.capital,
            'total_return': (self.capital / self.initial_capital - 1),
            'model_performances': self.model_performances,
            'regime_performance': self.regime_performance,
            'structural_changes': self.regime_changes
        }

        # Calculate aggregate metrics
        all_returns = []
        for model_id, perf in self.model_performances.items():
            all_returns.extend(perf['returns'])

        if all_returns:
            summary['aggregate_sharpe'] = self._calculate_sharpe_ratio(all_returns)
            summary['aggregate_win_rate'] = np.mean(np.array(all_returns) > 0)
        else:
            summary['aggregate_sharpe'] = 0
            summary['aggregate_win_rate'] = 0

        return summary

# =============================================================================
# PERFORMANCE METRICS
# =============================================================================
class AdvancedMetrics:
    def __init__(self, returns, benchmark_returns=None):
        self.returns = np.array(returns)
        self.benchmark_returns = benchmark_returns

    def calculate_all_metrics(self):
        if len(self.returns) < 2:
            return self._empty_metrics()

        metrics = {}
        metrics['Total_Return'] = np.prod(1 + self.returns) - 1
        metrics['Annual_Return'] = (1 + metrics['Total_Return']) ** (252 * 24 / len(self.returns)) - 1
        metrics['Volatility'] = np.std(self.returns) * np.sqrt(252 * 24)
        metrics['Sharpe'] = metrics['Annual_Return'] / metrics['Volatility'] if metrics['Volatility'] > 0 else 0

        downside_returns = self.returns[self.returns < 0]
        metrics['Downside_Deviation'] = np.std(downside_returns) * np.sqrt(252 * 24) if len(downside_returns) > 0 else 0
        metrics['Sortino'] = metrics['Annual_Return'] / metrics['Downside_Deviation'] if metrics['Downside_Deviation'] > 0 else 0

        cumulative = np.cumprod(1 + self.returns)
        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak) / peak
        metrics['Max_Drawdown'] = np.min(drawdown)
        metrics['Calmar'] = metrics['Annual_Return'] / abs(metrics['Max_Drawdown']) if metrics['Max_Drawdown'] != 0 else 0

        metrics['Win_Rate'] = np.mean(self.returns > 0)
        gross_profit = np.sum(self.returns[self.returns > 0])
        gross_loss = abs(np.sum(self.returns[self.returns < 0]))
        metrics['Profit_Factor'] = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        metrics['Skewness'] = stats.skew(self.returns) if len(self.returns) > 2 else 0
        metrics['Kurtosis'] = stats.kurtosis(self.returns) if len(self.returns) > 3 else 0

        metrics['Deflated_Sharpe'] = self.calculate_deflated_sharpe()

        return metrics

    def calculate_deflated_sharpe(self):
        if len(self.returns) < 2:
            return 0

        sharpe = self.calculate_all_metrics()['Sharpe']
        n = len(self.returns)

        variance_sharpe = (1 + 0.5 * sharpe**2) / (n - 1)
        std_sharpe = np.sqrt(variance_sharpe)

        if std_sharpe > 0:
            deflated_sharpe = stats.norm.cdf((sharpe - 0) / std_sharpe)
        else:
            deflated_sharpe = 0

        return deflated_sharpe

    def _empty_metrics(self):
        return {key: 0 for key in ['Total_Return', 'Annual_Return', 'Volatility', 'Sharpe',
                                  'Downside_Deviation', 'Sortino', 'Max_Drawdown', 'Calmar',
                                  'Win_Rate', 'Profit_Factor', 'Skewness', 'Kurtosis', 'Deflated_Sharpe']}

# =============================================================================
# PARAMETER OPTIMIZATION & CROSS-VALIDATION
# =============================================================================

class ParameterOptimizer:
    def __init__(self, param_grid=None):
        if param_grid is None:
            self.param_grid = {
                'volume_threshold': [200, 500, 1000],
                'forecast_horizon': [3, 5, 8],
                'kca_q': [0.00005, 0.0001, 0.0002],
                'velocity_threshold': [0.7, 1.0, 1.5],
                'acceleration_threshold': [0.3, 0.5, 0.7],
                'forecast_std_multiplier': [0.8, 1.0, 1.2],
                'weak_signal_threshold': [0.2, 0.3, 0.5]
            }
        else:
            self.param_grid = param_grid

    def optimize_parameters(self, df, test_size=0.2, min_bars=100):
        """
        Optimize parameters using in-sample data, validate on out-of-sample
        """
        # Split data (80% in-sample, 20% out-of-sample)
        split_idx = int(len(df) * (1 - test_size))
        in_sample_data = df.iloc[:split_idx]
        out_sample_data = df.iloc[split_idx:]

        print(f"  In-sample: {len(in_sample_data)} records, Out-sample: {len(out_sample_data)} records")

        best_params = None
        best_score = -np.inf
        results = []

        # Generate parameter combinations
        param_combinations = list(ParameterGrid(self.param_grid))
        print(f"  Testing {len(param_combinations)} parameter combinations...")

        for i, params in enumerate(param_combinations):
            if i % 50 == 0:
                print(f"  Progress: {i}/{len(param_combinations)}")

            try:
                # Test on in-sample data
                model = RobustKCATradingModel(**params, min_bars=min_bars)
                volume_bars = model.execute_trading(in_sample_data)

                if len(model.returns) > 10:  # Minimum returns for meaningful metrics
                    metrics_calc = AdvancedMetrics(model.returns)
                    metrics = metrics_calc.calculate_all_metrics()

                    # Use Deflated Sharpe as primary score
                    score = metrics['Deflated_Sharpe']

                    results.append({
                        'params': params,
                        'score': score,
                        'sharpe': metrics['Sharpe'],
                        'max_drawdown': metrics['Max_Drawdown'],
                        'win_rate': metrics['Win_Rate']
                    })

                    if score > best_score:
                        best_score = score
                        best_params = params.copy()

            except Exception:
                continue

        # Validate best parameters on out-of-sample
        if best_params:
            print(f"  Best in-sample Deflated Sharpe: {best_score:.4f}")

            # Out-of-sample validation
            model_os = RobustKCATradingModel(**best_params, min_bars=min_bars)
            volume_bars_os = model_os.execute_trading(out_sample_data)

            if len(model_os.returns) > 10:
                metrics_os = AdvancedMetrics(model_os.returns).calculate_all_metrics()
                print(f"  Out-of-sample Deflated Sharpe: {metrics_os['Deflated_Sharpe']:.4f}")

                return best_params, results, metrics_os

        return None, results, None

class RobustCrossValidation:
    def __init__(self, df, n_windows=10, min_window_size=10000, test_size=0.2):
        self.df = df.copy()
        self.n_windows = n_windows
        self.min_window_size = min_window_size
        self.test_size = test_size
        self.windows = []

    def generate_validation_windows(self):
        """Generate windows with proper in-sample/out-of-sample splits"""
        total_size = len(self.df)
        min_train_size = int(self.min_window_size * (1 - self.test_size))
        min_test_size = int(self.min_window_size * self.test_size)

        for window_id in range(self.n_windows):
            # Ensure we have enough data for both in-sample and out-of-sample
            max_start = total_size - self.min_window_size
            if max_start <= 0:
                raise ValueError("Dataset too small for the specified window size")

            start_idx = np.random.randint(0, max_start)
            window_size = np.random.randint(self.min_window_size,
                                          min(total_size - start_idx, self.min_window_size * 2))

            # Split into in-sample (80%) and out-of-sample (20%)
            split_idx = start_idx + int(window_size * (1 - self.test_size))

            in_sample_data = self.df.iloc[start_idx:split_idx].copy()
            out_sample_data = self.df.iloc[split_idx:start_idx + window_size].copy()

            self.windows.append({
                'window_id': window_id,
                'in_sample_data': in_sample_data,
                'out_sample_data': out_sample_data,
                'start_date': self.df.iloc[start_idx]['Date'],
                'end_date': self.df.iloc[start_idx + window_size - 1]['Date'],
                'in_sample_size': len(in_sample_data),
                'out_sample_size': len(out_sample_data)
            })

        return self.windows

# =============================================================================
# VISUALIZATION & ANALYSIS
# =============================================================================

def plot_structural_changes_with_trading(df, trading_model, save_path=None):
    """Create comprehensive visualization of structural changes and trading performance"""
    fig, axes = plt.subplots(4, 1, figsize=(15, 12), sharex=True)

    # Plot 1: Price and structural changes
    axes[0].plot(df['Date'], df['close'], label='Price', linewidth=1, alpha=0.7)

    # Mark structural changes
    if hasattr(trading_model, 'regime_changes') and trading_model.regime_changes:
        change_timestamps = [change['timestamp'] for change in trading_model.regime_changes]
        change_prices = [change['price'] for change in trading_model.regime_changes]

        axes[0].scatter(change_timestamps, change_prices, color='red', s=50,
                       zorder=5, label='Structural Changes')

    axes[0].set_title('Price Series with Structural Changes')
    axes[0].set_ylabel('Price')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Magic indicator
    if hasattr(trading_model, 'change_detector') and trading_model.change_detector.magic_history:
        magic_values = trading_model.change_detector.magic_history
        axes[1].plot(range(len(magic_values)), magic_values, label='Magic Indicator', color='orange')
        axes[1].axhline(y=trading_model.change_detector.change_threshold,
                       color='red', linestyle='--', label='Change Threshold')
        axes[1].set_title('Structural Change Indicator (Magic = std²/mean)')
        axes[1].set_ylabel('Magic Value')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    # Plot 3: Trading signals and positions
    if hasattr(trading_model, 'signals') and trading_model.signals:
        axes[2].plot(trading_model.timestamps, trading_model.signals,
                    label='Trading Signals', alpha=0.7)
        axes[2].plot(trading_model.timestamps, trading_model.positions,
                    label='Actual Positions', linewidth=2)
        axes[2].set_title('Trading Signals and Positions')
        axes[2].set_ylabel('Signal/Position')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

    # Plot 4: Portfolio performance
    if hasattr(trading_model, 'portfolio_values') and trading_model.portfolio_values:
        portfolio_returns = np.diff(trading_model.portfolio_values) / trading_model.portfolio_values[:-1]
        axes[3].plot(trading_model.timestamps[1:], portfolio_returns,
                    label='Daily Returns', alpha=0.7)
        axes[3].plot(trading_model.timestamps,
                    (np.array(trading_model.portfolio_values) / trading_model.initial_capital - 1) * 100,
                    label='Cumulative Return %', linewidth=2)
        axes[3].set_title('Portfolio Performance')
        axes[3].set_ylabel('Return (%)')
        axes[3].set_xlabel('Time')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📈 Structural change plot saved to: {save_path}")

    plt.show()
    return fig

# =============================================================================
# MAIN EXECUTION FUNCTIONS
# =============================================================================

def run_adaptive_trading_analysis(data_file=None, initial_capital=10000, use_adaptive=True):
    """
    Run complete adaptive trading analysis with structural change detection

    Parameters:
    - data_file: Path to your CSV file with columns: open,high,low,close,volume,Date
    - initial_capital: Starting capital for trading
    - use_adaptive: Whether to use adaptive model (True) or static model (False)
    """
    print("🚀 Starting KCA Trading Analysis")
    print("=" * 70)

    if data_file is None:
        possible_files = ['BTCUSDT_2025_short.csv']
        for file in possible_files:
            if os.path.exists(file):
                data_file = file
                break

        if data_file is None:
            print("❌ No data file found. Please specify the path to your data file.")
            return None

    print(f"📁 Loading data from: {data_file}")
    try:
        df = pd.read_csv(data_file)

        # Convert Date column to datetime
        df['Date'] = pd.to_datetime(df['Date'])

        print(f"✅ Loaded {len(df)} records")
        print(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"💰 Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        print(f"📊 Data columns: {', '.join(df.columns)}")

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

    if use_adaptive:
        print("\n🔄 Initializing ADAPTIVE KCA Trading Model...")

        base_params = {
            'volume_threshold': 600,
            'forecast_horizon': 5,
            'kca_q': 0.0001,
            'velocity_threshold': 1.0,
            'acceleration_threshold': 0.5,
            'forecast_std_multiplier': 1.2,
            'weak_signal_threshold': 0.3,
            'initial_capital': initial_capital,
            'change_window_size': 100,
            'change_threshold': 2.5,
            'min_post_change_observations': 50,
            'model_reset_threshold': 3.0
        }

        model = AdaptiveKCATradingModel(**base_params)
        model_type = "ADAPTIVE"
    else:
        print("\n🔄 Initializing STATIC KCA Trading Model...")

        base_params = {
            'volume_threshold': 600,
            'forecast_horizon': 5,
            'kca_q': 0.0001,
            'velocity_threshold': 1.0,
            'acceleration_threshold': 0.5,
            'forecast_std_multiplier': 1.2,
            'weak_signal_threshold': 0.3,
            'initial_capital': initial_capital
        }

        model = RobustKCATradingModel(**base_params)
        model_type = "STATIC"

    print("🎯 Executing trading...")
    start_time = time.time()

    if use_adaptive:
        volume_bars = model.execute_adaptive_trading(df)
    else:
        volume_bars = model.execute_trading(df)

    execution_time = time.time() - start_time
    print(f"⏱️  Execution completed in {execution_time:.1f} seconds")

    if volume_bars is not None and not volume_bars.empty:
        print("\n" + "="*70)
        print(f"{model_type} TRADING RESULTS")
        print("="*70)

        if use_adaptive:
            performance_summary = model.get_performance_summary()

            print(f"📊 Total Models Used: {performance_summary['total_models']}")
            print(f"🔄 Structural Changes Detected: {performance_summary['regime_changes']}")
            print(f"💰 Final Capital: ${performance_summary['current_capital']:.2f}")
            print(f"📈 Total Return: {performance_summary['total_return']*100:.2f}%")
            print(f"🎯 Aggregate Sharpe: {performance_summary['aggregate_sharpe']:.4f}")
            print(f"📊 Win Rate: {performance_summary['aggregate_win_rate']*100:.1f}%")

            # Show individual regime performances
            if performance_summary['regime_performance']:
                print(f"\n📈 Individual Regime Performance:")
                for regime_id, perf in performance_summary['regime_performance'].items():
                    print(f"   Model {regime_id}: Sharpe={perf['sharpe']:.4f}, Return={perf['total_return']*100:.2f}%")
        else:
            # For static model, calculate basic metrics
            if hasattr(model, 'returns') and model.returns:
                returns = np.array(model.returns)
                total_return = (model.capital / initial_capital - 1)
                sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
                win_rate = np.mean(returns > 0) * 100

                print(f"💰 Final Capital: ${model.capital:.2f}")
                print(f"📈 Total Return: {total_return*100:.2f}%")
                print(f"🎯 Sharpe Ratio: {sharpe:.4f}")
                print(f"📊 Win Rate: {win_rate:.1f}%")
                print(f"📉 Max Drawdown: {model._calculate_max_drawdown(model.portfolio_values)*100:.2f}%")

        # Create visualization
        charts_dir = os.path.join(RESULTS_DIR, 'charts')
        plot_path = os.path.join(charts_dir, f"{model_type.lower()}_trading_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")

        plot_structural_changes_with_trading(df, model, plot_path)

        # Save results
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'model_type': model_type,
            'parameters': base_params,
            'execution_time': execution_time,
            'data_info': {
                'source_file': data_file,
                'records_processed': len(df),
                'date_range': [df['Date'].min().isoformat(), df['Date'].max().isoformat()]
            }
        }

        if use_adaptive:
            results_data['performance_summary'] = performance_summary
        else:
            results_data['performance'] = {
                'final_capital': model.capital,
                'total_return': (model.capital / initial_capital - 1),
                'sharpe': sharpe,
                'win_rate': win_rate
            }

        results_path = os.path.join(RESULTS_DIR, 'data', f"{model_type.lower()}_trading_results.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(results_data, f)

        print(f"\n💾 Results saved to: {results_path}")
        print(f"📊 Charts saved to: {plot_path}")

        return model, results_data, volume_bars
    else:
        print("❌ Trading execution failed to produce results")
        return None, None, None

def run_improved_adaptive_trading(data_file=None, initial_capital=10000):
    """
    IMPROVED: Run adaptive trading with better error handling and diagnostics
    """
    print("🚀 Starting IMPROVED Adaptive KCA Trading")
    print("=" * 70)

    if data_file is None:
        possible_files = ['BTCUSDT_2025_short.csv']
        for file in possible_files:
            if os.path.exists(file):
                data_file = file
                break

        if data_file is None:
            print("❌ No data file found.")
            return None

    print(f"📁 Loading data from: {data_file}")
    try:
        df = pd.read_csv(data_file)
        df['Date'] = pd.to_datetime(df['Date'])
        print(f"✅ Loaded {len(df)} records, Date range: {df['Date'].min()} to {df['Date'].max()}")

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

    # Use more conservative parameters for better stability
    base_params = {
        'volume_threshold': 800,  # Higher threshold for more stable bars
        'forecast_horizon': 5,
        'kca_q': 0.0001,
        'velocity_threshold': 1.2,  # More conservative
        'acceleration_threshold': 0.6,
        'forecast_std_multiplier': 1.5,  # More cautious
        'weak_signal_threshold': 0.2,
        'initial_capital': initial_capital,
        'change_window_size': 150,  # Larger window for more stable detection
        'change_threshold': 3.0,    # Higher threshold to avoid false positives
        'min_post_change_observations': 80,  # More data for model rebuilding
        'model_reset_threshold': 4.0  # Higher threshold for more significant changes
    }

    print("\n🔄 Initializing IMPROVED Adaptive KCA Model...")
    adaptive_model = AdaptiveKCATradingModel(**base_params)

    print("🎯 Executing improved adaptive trading...")
    start_time = time.time()

    volume_bars = adaptive_model.execute_adaptive_trading(df)

    execution_time = time.time() - start_time
    print(f"⏱️  Execution completed in {execution_time:.1f} seconds")

    if volume_bars is not None and not volume_bars.empty and len(adaptive_model.returns) > 0:
        print("\n" + "="*70)
        print("IMPROVED ADAPTIVE TRADING RESULTS")
        print("="*70)

        performance_summary = adaptive_model.get_performance_summary()

        print(f"📊 Total Models Used: {performance_summary['total_models']}")
        print(f"🔄 Structural Changes Detected: {performance_summary['regime_changes']}")
        print(f"💰 Final Capital: ${performance_summary['current_capital']:.2f}")
        print(f"📈 Total Return: {performance_summary['total_return']*100:+.2f}%")
        print(f"🎯 Aggregate Sharpe: {performance_summary['aggregate_sharpe']:.4f}")
        print(f"📊 Win Rate: {performance_summary['aggregate_win_rate']*100:.1f}%")

        # Show regime performances
        if performance_summary['regime_performance']:
            print(f"\n📈 Individual Regime Performance:")
            for regime_id, perf in performance_summary['regime_performance'].items():
                print(f"   Model {regime_id}: Sharpe={perf['sharpe']:.4f}, Return={perf['total_return']*100:+.2f}%")

        # Save results
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'performance_summary': performance_summary,
            'parameters': base_params,
            'execution_time': execution_time
        }

        results_path = os.path.join(RESULTS_DIR, 'data', "improved_adaptive_results.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(results_data, f)

        print(f"\n💾 Results saved to: {results_path}")

        return adaptive_model, performance_summary, volume_bars
    else:
        print("❌ Trading execution failed to produce meaningful results")
        return None, None, None

def compare_adaptive_vs_static(data_file=None, initial_capital=10000):
    """Compare adaptive vs static model performance"""
    print("🔬 COMPARING ADAPTIVE vs STATIC MODELS")
    print("=" * 50)

    # Run adaptive model
    print("\n1. Running ADAPTIVE model...")
    adaptive_model, adaptive_results, adaptive_bars = run_adaptive_trading_analysis(
        data_file, initial_capital, use_adaptive=True
    )

    # Run static model
    print("\n2. Running STATIC model...")
    static_model, static_results, static_bars = run_adaptive_trading_analysis(
        data_file, initial_capital, use_adaptive=False
    )

    # Compare results
    if adaptive_results and static_results:
        print("\n" + "="*50)
        print("COMPARISON RESULTS")
        print("="*50)

        if 'performance_summary' in adaptive_results:
            adaptive_return = adaptive_results['performance_summary']['total_return']
            adaptive_sharpe = adaptive_results['performance_summary']['aggregate_sharpe']
        else:
            adaptive_return = adaptive_results.get('performance', {}).get('total_return', 0)
            adaptive_sharpe = adaptive_results.get('performance', {}).get('sharpe', 0)

        static_return = static_results.get('performance', {}).get('total_return', 0)
        static_sharpe = static_results.get('performance', {}).get('sharpe', 0)

        print(f"Adaptive Model - Return: {adaptive_return*100:+.2f}%, Sharpe: {adaptive_sharpe:.4f}")
        print(f"Static Model    - Return: {static_return*100:+.2f}%, Sharpe: {static_sharpe:.4f}")
        print(f"Improvement     - Return: {(adaptive_return - static_return)*100:+.2f}%, Sharpe: {adaptive_sharpe - static_sharpe:+.4f}")

        comparison = {
            'adaptive': adaptive_results,
            'static': static_results,
            'improvement': {
                'return_improvement': (adaptive_return - static_return) * 100,
                'sharpe_improvement': adaptive_sharpe - static_sharpe
            }
        }

        # Save comparison results
        comparison_path = os.path.join(RESULTS_DIR, 'data', "model_comparison.pkl")
        with open(comparison_path, 'wb') as f:
            pickle.dump(comparison, f)

        print(f"\n📊 Comparison saved to: {comparison_path}")
        return comparison

    return None

# =============================================================================
# QUICK DIAGNOSTIC FUNCTION
# =============================================================================

def diagnose_data_issues(data_file):
    """Run quick diagnostics on your data file"""
    print("🔍 Running Data Diagnostics...")

    try:
        df = pd.read_csv(data_file)
        print(f"✅ Data loaded: {len(df)} rows, {len(df.columns)} columns")
        print(f"📊 Columns: {list(df.columns)}")
        print(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"💰 Price stats: Min=${df['close'].min():.2f}, Max=${df['close'].max():.2f}, Mean=${df['close'].mean():.2f}")
        print(f"📈 Volume stats: Min={df['volume'].min():.2f}, Max={df['volume'].max():.2f}, Mean={df['volume'].mean():.2f}")

        # Test volume bar creation
        test_bars = create_volume_bars(df.head(1000), volume_threshold=500)
        print(f"🧪 Volume bar test: {len(test_bars)} bars created from 1000 rows")
        if len(test_bars) > 0:
            print(f"    Bar columns: {list(test_bars.columns)}")

        return True

    except Exception as e:
        print(f"❌ Data diagnostic failed: {e}")
        return False

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("KCA Trading with Structural Change Detection")
    print("=" * 60)

    # Check system resources
    print("Checking system resources...")
    cpu_count = os.cpu_count()
    memory_info = psutil.virtual_memory()

    print(f"CPU Cores: {cpu_count}")
    print(f"Total RAM: {memory_info.total / (1024**3):.1f} GB")
    print(f"Available RAM: {memory_info.available / (1024**3):.1f} GB")

    # Get user input
    data_file = input("\nEnter the path to your data file (or press Enter for auto-detection): ").strip()
    if data_file == "":
        data_file = None

    # Run diagnostics first
    if data_file and os.path.exists(data_file):
        diagnose_data_issues(data_file)

    print("\nSelect analysis type:")
    print("1. Improved Adaptive Trading (Recommended)")
    print("2. Original Adaptive Trading")
    print("3. Static Trading Only")
    print("4. Compare Adaptive vs Static")

    choice = input("Enter choice (1-4, default=1): ").strip()
    if choice == "":
        choice = "1"

    initial_capital = input("Enter initial capital (default=10000): ").strip()
    if initial_capital == "":
        initial_capital = 10000
    else:
        initial_capital = float(initial_capital)

    if choice == "2":
        print("\n🔄 Running Original Adaptive Trading...")
        model, results, bars = run_adaptive_trading_analysis(data_file, initial_capital, use_adaptive=True)
    elif choice == "3":
        print("\n🔄 Running Static Trading...")
        model, results, bars = run_adaptive_trading_analysis(data_file, initial_capital, use_adaptive=False)
    elif choice == "4":
        print("\n🔬 Starting MODEL COMPARISON...")
        comparison = compare_adaptive_vs_static(data_file, initial_capital)
    else:
        print("\n🚀 Running IMPROVED Adaptive Trading...")
        model, results, bars = run_improved_adaptive_trading(data_file, initial_capital)

    if (choice != "4" and model and results) or (choice == "4" and comparison):
        print(f"\n🎉 ANALYSIS COMPLETED!")
        print(f"📁 All results saved in: {RESULTS_DIR}")
    else:
        print("\n❌ ANALYSIS FAILED")
