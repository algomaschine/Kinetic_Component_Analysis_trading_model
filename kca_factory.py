# =============================================================================
# IMPORTS
# =============================================================================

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

# Set matplotlib backend for better compatibility
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

warnings.filterwarnings('ignore')

# =============================================================================
# LOCAL DIRECTORY SETUP
# =============================================================================

def setup_local_environment():
    """Set up local directories for results"""
    # Create results directory in current working directory
    RESULTS_DIR = os.path.join(os.getcwd(), "kca_results")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Create subdirectories for better organization
    subdirs = ['charts', 'reports', 'data', 'models']
    for subdir in subdirs:
        os.makedirs(os.path.join(RESULTS_DIR, subdir), exist_ok=True)
    
    print(f"Results will be saved to: {RESULTS_DIR}")
    print(f"Subdirectories created: {', '.join(subdirs)}")
    return RESULTS_DIR

RESULTS_DIR = setup_local_environment()

# =============================================================================
# SYSTEM OPTIMIZATION FUNCTIONS
# =============================================================================

def get_optimal_worker_count():
    """Get optimal number of workers based on available CPUs and memory"""
    cpu_count = os.cpu_count()
    available_memory_gb = psutil.virtual_memory().available / (1024 ** 3)
    
    # Be conservative - leave 1 core free for system and account for memory
    if cpu_count:
        # For CPU-bound tasks, use n-1 cores
        optimal_workers = min(cpu_count - 1, 6)  # Max 6 even if more cores
    else:
        optimal_workers = 4  # Default fallback
    
    # Reduce workers if low memory
    if available_memory_gb < 4:
        optimal_workers = min(optimal_workers, 2)
    elif available_memory_gb < 8:
        optimal_workers = min(optimal_workers, 4)
    
    print(f"CPU cores detected: {cpu_count}")
    print(f"Available memory: {available_memory_gb:.1f} GB")
    print(f"Using {optimal_workers} workers for parallel processing")
    
    return optimal_workers

def estimate_eta(start_time, completed, total):
    """Estimate time remaining"""
    if completed == 0:
        return "Calculating..."
    
    elapsed = time.time() - start_time
    time_per_item = elapsed / completed
    remaining_items = total - completed
    remaining_time = time_per_item * remaining_items
    
    if remaining_time < 60:
        return f"{remaining_time:.0f}s"
    elif remaining_time < 3600:
        return f"{remaining_time/60:.0f}m {remaining_time%60:.0f}s"
    else:
        return f"{remaining_time/3600:.0f}h {remaining_time%3600/60:.0f}m"

# =============================================================================
# CORE KCA IMPLEMENTATION
# =============================================================================

def fitKCA(t, z, q=0.0001, fwd=0, h=None):
    """
    Kinetic Component Analysis - Fixed version without EM recursion
    """
    try:
        if h is None:
            h = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 1
        
        A = np.array([[1, h, 0.5 * h**2],
                      [0, 1, h],
                      [0, 0, 1]])
        
        Q = q * np.eye(A.shape[0])
        H = np.array([[1, 0, 0]])
        
        # Use fixed parameters instead of EM to avoid recursion
        kf = KalmanFilter(
            transition_matrices=A,
            observation_matrices=H, 
            transition_covariance=Q,
            observation_covariance=np.array([[1e-4]]),  # Fixed observation noise
            initial_state_mean=[z[0], 0, 0],
            initial_state_covariance=np.eye(3) * 1.0
        )
        
        # Use filter instead of smooth for better numerical stability
        x_mean, x_covar = kf.filter(z)
        
        # Forecasting
        if fwd > 0:
            for _ in range(fwd):
                x_mean_, x_covar_ = kf.filter_update(
                    filtered_state_mean=x_mean[-1],
                    filtered_state_covariance=x_covar[-1]
                )
                x_mean = np.append(x_mean, [x_mean_], axis=0)
                x_covar_new = np.expand_dims(x_covar_, axis=0)
                x_covar = np.append(x_covar, x_covar_new, axis=0)
        
        # Calculate standard deviations
        x_std = np.sqrt(np.abs(x_covar[:, 0, 0])).reshape(-1, 1)
        for i in range(1, x_covar.shape[1]):
            x_std_ = np.sqrt(np.abs(x_covar[:, i, i]))
            x_std = np.append(x_std, x_std_.reshape(-1, 1), axis=1)
        
        return x_mean, x_std, x_covar
    
    except Exception as e:
        print(f"KCA fitting error: {str(e)}")
        # Fallback: return simple estimates
        x_mean = np.zeros((len(z), 3))
        x_mean[:, 0] = z
        x_std = np.ones((len(z), 3)) * 0.1
        x_covar = np.zeros((len(z), 3, 3))
        return x_mean, x_std, x_covar

# =============================================================================
# DATA PROCESSING
# =============================================================================

def create_volume_bars(df, volume_threshold=500, price_column='close', volume_column='volume'):
    """
    Convert 1min data to volume bars using VWAP
    """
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
        """Reset trading state for new window"""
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
        """Execute trading with robust error handling"""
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
        
        # Basic metrics
        metrics['Total_Return'] = np.prod(1 + self.returns) - 1
        metrics['Annual_Return'] = (1 + metrics['Total_Return']) ** (252 * 24 / len(self.returns)) - 1
        metrics['Volatility'] = np.std(self.returns) * np.sqrt(252 * 24)
        metrics['Sharpe'] = metrics['Annual_Return'] / metrics['Volatility'] if metrics['Volatility'] > 0 else 0
        
        # Downside metrics
        downside_returns = self.returns[self.returns < 0]
        metrics['Downside_Deviation'] = np.std(downside_returns) * np.sqrt(252 * 24) if len(downside_returns) > 0 else 0
        metrics['Sortino'] = metrics['Annual_Return'] / metrics['Downside_Deviation'] if metrics['Downside_Deviation'] > 0 else 0
        
        # Drawdown metrics
        cumulative = np.cumprod(1 + self.returns)
        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak) / peak
        metrics['Max_Drawdown'] = np.min(drawdown)
        metrics['Calmar'] = metrics['Annual_Return'] / abs(metrics['Max_Drawdown']) if metrics['Max_Drawdown'] != 0 else 0
        
        # Additional metrics
        metrics['Win_Rate'] = np.mean(self.returns > 0)
        gross_profit = np.sum(self.returns[self.returns > 0])
        gross_loss = abs(np.sum(self.returns[self.returns < 0]))
        metrics['Profit_Factor'] = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        metrics['Skewness'] = stats.skew(self.returns) if len(self.returns) > 2 else 0
        metrics['Kurtosis'] = stats.kurtosis(self.returns) if len(self.returns) > 3 else 0
        
        # Deflated Sharpe Ratio (López de Prado)
        metrics['Deflated_Sharpe'] = self.calculate_deflated_sharpe()
        
        return metrics
    
    def calculate_deflated_sharpe(self):
        """Calculate Deflated Sharpe Ratio as per López de Prado"""
        if len(self.returns) < 2:
            return 0
            
        sharpe = self.calculate_all_metrics()['Sharpe']
        n = len(self.returns)
        
        # Approximation of the variance of Sharpe ratio under null
        variance_sharpe = (1 + 0.5 * sharpe**2) / (n - 1)
        std_sharpe = np.sqrt(variance_sharpe)
        
        # Deflated Sharpe Ratio (probability that true Sharpe > 0)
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
# HTML REPORT GENERATION
# =============================================================================

class HTMLReportGenerator:
    def __init__(self, results_dir):
        self.results_dir = results_dir
        self.reports_dir = os.path.join(results_dir, 'reports')
        os.makedirs(self.reports_dir, exist_ok=True)
    
    def generate_main_report(self, window_performances, aggregate_metrics, best_params, analysis_time):
        """Generate comprehensive HTML report"""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = os.path.join(self.reports_dir, f'kca_analysis_report_{timestamp}.html')
        
        # Calculate additional statistics
        sharpe_ratios = [p['sharpe'] for p in window_performances]
        deflated_sharpes = [p['deflated_sharpe'] for p in window_performances]
        max_drawdowns = [p['max_drawdown'] for p in window_performances]
        win_rates = [p['win_rate'] for p in window_performances]
        
        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>KCA Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
                .section {{ margin-bottom: 30px; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }}
                .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 15px; }}
                .metric-card {{ background: #f8f9fa; padding: 15px; border-radius: 6px; border-left: 4px solid #667eea; }}
                .metric-value {{ font-size: 1.5em; font-weight: bold; color: #333; }}
                .positive {{ color: #28a745; }}
                .negative {{ color: #dc3545; }}
                table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
                th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background-color: #f8f9fa; }}
                .param-table {{ font-family: monospace; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🎯 Kinetic Component Analysis (KCA) Report</h1>
                    <p>Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Analysis Time: {analysis_time:.1f} minutes</p>
                </div>
                
                <div class="section">
                    <h2>📊 Executive Summary</h2>
                    <div class="metric-grid">
                        <div class="metric-card">
                            <div>Windows Processed</div>
                            <div class="metric-value">{len(window_performances)}</div>
                        </div>
                        <div class="metric-card">
                            <div>Mean Sharpe Ratio</div>
                            <div class="metric-value {'positive' if aggregate_metrics['mean_sharpe'] > 0 else 'negative'}">{aggregate_metrics['mean_sharpe']:.4f}</div>
                        </div>
                        <div class="metric-card">
                            <div>Mean Deflated Sharpe</div>
                            <div class="metric-value {'positive' if aggregate_metrics['mean_deflated_sharpe'] > 0.8 else 'negative'}">{aggregate_metrics['mean_deflated_sharpe']:.4f}</div>
                        </div>
                        <div class="metric-card">
                            <div>Sharpe Hit Rate</div>
                            <div class="metric-value {'positive' if aggregate_metrics['sharpe_hit_rate'] > 0.5 else 'negative'}">{aggregate_metrics['sharpe_hit_rate']:.4f}</div>
                        </div>
                    </div>
                </div>
                
                <div class="section">
                    <h2>⚙️ Optimal Parameters</h2>
                    <div class="param-table">
                        <pre>{json.dumps(ast.literal_eval(best_params), indent=2)}</pre>
                    </div>
                </div>
                
                <div class="section">
                    <h2>📈 Detailed Performance Metrics</h2>
                    <table>
                        <tr>
                            <th>Metric</th>
                            <th>Mean</th>
                            <th>Std Dev</th>
                            <th>Min</th>
                            <th>Max</th>
                        </tr>
                        <tr>
                            <td>Sharpe Ratio</td>
                            <td>{np.mean(sharpe_ratios):.4f}</td>
                            <td>{np.std(sharpe_ratios):.4f}</td>
                            <td>{np.min(sharpe_ratios):.4f}</td>
                            <td>{np.max(sharpe_ratios):.4f}</td>
                        </tr>
                        <tr>
                            <td>Deflated Sharpe</td>
                            <td>{np.mean(deflated_sharpes):.4f}</td>
                            <td>{np.std(deflated_sharpes):.4f}</td>
                            <td>{np.min(deflated_sharpes):.4f}</td>
                            <td>{np.max(deflated_sharpes):.4f}</td>
                        </tr>
                        <tr>
                            <td>Max Drawdown</td>
                            <td>{np.mean(max_drawdowns):.4f}</td>
                            <td>{np.std(max_drawdowns):.4f}</td>
                            <td>{np.min(max_drawdowns):.4f}</td>
                            <td>{np.max(max_drawdowns):.4f}</td>
                        </tr>
                        <tr>
                            <td>Win Rate</td>
                            <td>{np.mean(win_rates):.4f}</td>
                            <td>{np.std(win_rates):.4f}</td>
                            <td>{np.min(win_rates):.4f}</td>
                            <td>{np.max(win_rates):.4f}</td>
                        </tr>
                    </table>
                </div>
                
                <div class="section">
                    <h2>🔍 Window-by-Window Results</h2>
                    <table>
                        <tr>
                            <th>Window ID</th>
                            <th>Sharpe</th>
                            <th>Deflated Sharpe</th>
                            <th>Max Drawdown</th>
                            <th>Win Rate</th>
                            <th>Annual Return</th>
                        </tr>
        """
        
        # Add window results
        for perf in window_performances:
            html_content += f"""
                        <tr>
                            <td>{perf['window_id']}</td>
                            <td class="{ 'positive' if perf['sharpe'] > 0 else 'negative' }">{perf['sharpe']:.4f}</td>
                            <td class="{ 'positive' if perf['deflated_sharpe'] > 0.8 else 'negative' }">{perf['deflated_sharpe']:.4f}</td>
                            <td class="{ 'positive' if perf['max_drawdown'] > -0.1 else 'negative' }">{perf['max_drawdown']:.4f}</td>
                            <td class="{ 'positive' if perf['win_rate'] > 0.5 else 'negative' }">{perf['win_rate']:.4f}</td>
                            <td class="{ 'positive' if perf['annual_return'] > 0 else 'negative' }">{perf['annual_return']:.4f}</td>
                        </tr>
            """
        
        html_content += """
                    </table>
                </div>
                
                <div class="section">
                    <h2>📋 System Information</h2>
                    <div class="metric-grid">
                        <div class="metric-card">
                            <div>CPU Cores</div>
                            <div class="metric-value">{}</div>
                        </div>
                        <div class="metric-card">
                            <div>Available Memory</div>
                            <div class="metric-value">{:.1f} GB</div>
                        </div>
                        <div class="metric-card">
                            <div>Workers Used</div>
                            <div class="metric-value">{}</div>
                        </div>
                        <div class="metric-card">
                            <div>Python Version</div>
                            <div class="metric-value">{}</div>
                        </div>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """.format(
            os.cpu_count(),
            psutil.virtual_memory().available / (1024 ** 3),
            get_optimal_worker_count(),
            ".".join(map(str, sys.version_info[:3]))
        )
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"📊 HTML report saved to: {report_path}")
        return report_path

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
# OPTIMIZED MULTIPROCESSING FUNCTIONS
# =============================================================================

def save_checkpoint(state, filename="checkpoint.pkl"):
    """Save current state to local directory"""
    filepath = os.path.join(RESULTS_DIR, 'data', filename)
    with open(filepath, 'wb') as f:
        pickle.dump(state, f)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(filename="checkpoint.pkl"):
    """Load saved state from local directory"""
    filepath = os.path.join(RESULTS_DIR, 'data', filename)
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    return None

def optimize_single_window_parallel(args):
    """Optimize parameters for a single window - optimized for parallel processing"""
    window_data, param_grid = args
    
    try:
        # Set process priority to avoid system slowdown (Unix-like systems only)
        try:
            if hasattr(os, 'nice'):
                os.nice(10)  # Lower priority to avoid system freeze
        except:
            pass
        
        print(f"Optimizing window {window_data['window_id']} (PID: {os.getpid()})...")
        optimizer = ParameterOptimizer(param_grid)
        best_params, in_sample_results, out_sample_metrics = optimizer.optimize_parameters(
            window_data['in_sample_data'],
            test_size=0.2,
            min_bars=50
        )
        
        if best_params and out_sample_metrics:
            # Save individual window result immediately
            window_result_path = os.path.join(RESULTS_DIR, 'data', f"window_{window_data['window_id']}_result.pkl")
            with open(window_result_path, 'wb') as f:
                pickle.dump({
                    'window_id': window_data['window_id'],
                    'best_params': best_params,
                    'out_sample_metrics': out_sample_metrics,
                    'in_sample_results': in_sample_results[:5]  # Top 5 results
                }, f)
            
            print(f"✅ Window {window_data['window_id']} completed successfully")
            return {
                'window_id': window_data['window_id'],
                'best_params': best_params,
                'out_sample_metrics': out_sample_metrics,
                'in_sample_results': in_sample_results[:5]
            }
    except Exception as e:
        print(f"❌ Optimization error in window {window_data['window_id']}: {str(e)}")
    
    return None

def process_window_chunk(args):
    """Process a chunk of windows - used for better load balancing"""
    chunk, param_grid = args
    chunk_results = []
    
    for window in chunk:
        result = optimize_single_window_parallel((window, param_grid))
        if result:
            chunk_results.append(result)
    
    return chunk_results

def run_parallel_optimization(windows, param_grid, n_workers):
    """Run optimization in parallel with chunking for better performance"""
    all_results = []
    
    # Process windows in chunks to avoid memory issues
    chunk_size = max(1, len(windows) // n_workers)
    chunks = [windows[i:i + chunk_size] for i in range(0, len(windows), chunk_size)]
    
    print(f"Processing {len(windows)} windows in {len(chunks)} chunks with {n_workers} workers")
    
    start_time = time.time()
    
    # Use multiprocessing with proper guard for Windows
    if __name__ == "__main__" or __name__ == "kca_local":
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            # Submit chunks for processing
            chunk_tasks = [(chunk, param_grid) for chunk in chunks]
            future_to_chunk = {executor.submit(process_window_chunk, task): task for task in chunk_tasks}
            
            # Collect results
            for future in future_to_chunk:
                try:
                    chunk_results = future.result(timeout=7200)  # 2-hour timeout per chunk
                    all_results.extend(chunk_results)
                    print(f"✅ Chunk completed: {len(chunk_results)} results")
                except Exception as e:
                    print(f"❌ Chunk failed: {e}")
    
    total_time = time.time() - start_time
    print(f"Parallel processing completed in {total_time/60:.1f} minutes")
    
    return all_results

# =============================================================================
# VISUALIZATION & ANALYSIS
# =============================================================================

def create_robust_validation_plots(window_performances, aggregate_metrics, save_plots=True):
    """Create visualizations for robust validation results with auto-save"""
    
    fig = plt.figure(figsize=(20, 12))
    
    # Plot 1: Sharpe ratio distribution across windows
    ax1 = plt.subplot(2, 3, 1)
    sharpe_ratios = [p['sharpe'] for p in window_performances]
    ax1.hist(sharpe_ratios, bins=15, alpha=0.7, edgecolor='black', color='skyblue')
    ax1.axvline(x=np.mean(sharpe_ratios), color='red', linestyle='--', 
                label=f'Mean: {np.mean(sharpe_ratios):.4f}')
    ax1.set_title('Out-of-Sample Sharpe Ratio Distribution')
    ax1.set_xlabel('Sharpe Ratio')
    ax1.set_ylabel('Frequency')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Deflated Sharpe ratio distribution
    ax2 = plt.subplot(2, 3, 2)
    deflated_sharpes = [p['deflated_sharpe'] for p in window_performances]
    ax2.hist(deflated_sharpes, bins=15, alpha=0.7, edgecolor='black', color='lightgreen')
    ax2.axvline(x=np.mean(deflated_sharpes), color='red', linestyle='--',
                label=f'Mean: {np.mean(deflated_sharpes):.4f}')
    ax2.axvline(x=0.95, color='orange', linestyle=':', label='95% Confidence')
    ax2.set_title('Deflated Sharpe Ratio Distribution')
    ax2.set_xlabel('Deflated Sharpe')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Maximum drawdown distribution
    ax3 = plt.subplot(2, 3, 3)
    max_drawdowns = [p['max_drawdown'] for p in window_performances]
    ax3.hist(max_drawdowns, bins=15, alpha=0.7, edgecolor='black', color='lightcoral')
    ax3.axvline(x=np.mean(max_drawdowns), color='red', linestyle='--',
                label=f'Mean: {np.mean(max_drawdowns):.4f}')
    ax3.set_title('Maximum Drawdown Distribution')
    ax3.set_xlabel('Max Drawdown')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Win rate distribution
    ax4 = plt.subplot(2, 3, 4)
    win_rates = [p['win_rate'] for p in window_performances]
    ax4.hist(win_rates, bins=15, alpha=0.7, edgecolor='black', color='gold')
    ax4.axvline(x=np.mean(win_rates), color='red', linestyle='--',
                label=f'Mean: {np.mean(win_rates):.4f}')
    ax4.set_title('Win Rate Distribution')
    ax4.set_xlabel('Win Rate')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Performance consistency scatter
    ax5 = plt.subplot(2, 3, 5)
    ax5.scatter(sharpe_ratios, max_drawdowns, alpha=0.6, c=deflated_sharpes, cmap='viridis')
    ax5.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax5.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    ax5.set_xlabel('Sharpe Ratio')
    ax5.set_ylabel('Max Drawdown')
    ax5.set_title('Performance vs Risk Scatter')
    plt.colorbar(ax5.collections[0], ax=ax5, label='Deflated Sharpe')
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Parameter stability analysis
    ax6 = plt.subplot(2, 3, 6)
    metrics_to_plot = ['Sharpe', 'Deflated Sharpe', 'Win Rate', 'Max Drawdown']
    performance_ranges = []
    
    for metric in metrics_to_plot:
        if metric == 'Sharpe':
            values = sharpe_ratios
        elif metric == 'Deflated Sharpe':
            values = deflated_sharpes
        elif metric == 'Win Rate':
            values = win_rates
        else:  # Max Drawdown
            values = max_drawdowns
        
        # Normalize range (0-1) where 1 is best
        if metric == 'Max Drawdown':
            # For drawdown, less negative is better
            normalized_range = 1 - (np.std(values) / (np.max(values) - np.min(values))) if np.max(values) != np.min(values) else 1
        else:
            normalized_range = 1 - (np.std(values) / (np.max(values) - np.min(values))) if np.max(values) != np.min(values) else 1
        
        performance_ranges.append(normalized_range)
    
    bars = ax6.bar(metrics_to_plot, performance_ranges, color=['blue', 'green', 'orange', 'red'])
    ax6.set_ylim(0, 1)
    ax6.set_ylabel('Stability Score (1 = Most Stable)')
    ax6.set_title('Parameter Stability Across Windows')
    
    # Add value labels on bars
    for bar, value in zip(bars, performance_ranges):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_plots:
        # Save the figure
        charts_dir = os.path.join(RESULTS_DIR, 'charts')
        plot_path = os.path.join(charts_dir, f"validation_plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Plot saved to: {plot_path}")
    
    plt.show()
    
    return fig

def analyze_optimization_results(optimization_results, windows, df):
    """Analyze and visualize optimization results"""
    
    # Extract best parameters and their performance
    window_performances = []
    all_out_sample_metrics = []
    
    for result in optimization_results:
        window_id = result['window_id']
        best_params = result['best_params']
        metrics = result['out_sample_metrics']
        
        window_performances.append({
            'window_id': window_id,
            'best_params': best_params,
            'sharpe': metrics['Sharpe'],
            'deflated_sharpe': metrics['Deflated_Sharpe'],
            'max_drawdown': metrics['Max_Drawdown'],
            'win_rate': metrics['Win_Rate'],
            'annual_return': metrics['Annual_Return']
        })
        
        all_out_sample_metrics.append(metrics)
    
    # Calculate aggregate statistics
    sharpe_ratios = [p['sharpe'] for p in window_performances]
    deflated_sharpes = [p['deflated_sharpe'] for p in window_performances]
    max_drawdowns = [p['max_drawdown'] for p in window_performances]
    
    aggregate_metrics = {
        'mean_sharpe': np.mean(sharpe_ratios),
        'std_sharpe': np.std(sharpe_ratios),
        'mean_deflated_sharpe': np.mean(deflated_sharpes),
        'sharpe_hit_rate': np.mean(np.array(sharpe_ratios) > 0),
        'mean_max_drawdown': np.mean(max_drawdowns),
        'consistency_score': np.mean(deflated_sharpes) * (1 - np.std(sharpe_ratios)),
        'n_successful_windows': len(optimization_results)
    }
    
    # Find most frequently optimal parameters
    param_frequency = {}
    for performance in window_performances:
        params_key = str(performance['best_params'])
        param_frequency[params_key] = param_frequency.get(params_key, 0) + 1
    
    most_frequent_params = max(param_frequency.items(), key=lambda x: x[1])
    
    print("\n" + "="*80)
    print("ROBUST VALIDATION RESULTS")
    print("="*80)
    print(f"Successful windows: {aggregate_metrics['n_successful_windows']}/{len(windows)}")
    print(f"Mean Out-of-Sample Sharpe: {aggregate_metrics['mean_sharpe']:.4f} ± {aggregate_metrics['std_sharpe']:.4f}")
    print(f"Mean Deflated Sharpe: {aggregate_metrics['mean_deflated_sharpe']:.4f}")
    print(f"Sharpe Hit Rate: {aggregate_metrics['sharpe_hit_rate']:.4f}")
    print(f"Mean Max Drawdown: {aggregate_metrics['mean_max_drawdown']:.4f}")
    print(f"Strategy Consistency Score: {aggregate_metrics['consistency_score']:.4f}")
    
    print(f"\nMost frequent optimal parameters (appeared {most_frequent_params[1]} times):")
    print(most_frequent_params[0])
    
    # Create comprehensive visualizations
    create_robust_validation_plots(window_performances, aggregate_metrics)
    
    return window_performances, aggregate_metrics, most_frequent_params[0]

def quick_plot_results(results_data, title="KCA Validation Results"):
    """Create a quick summary plot and save it"""
    if not results_data:
        print("No results to plot")
        return
    
    # Extract data for plotting
    sharpe_ratios = [r['sharpe'] for r in results_data]
    deflated_sharpes = [r['deflated_sharpe'] for r in results_data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Sharpe distribution
    ax1.hist(sharpe_ratios, bins=10, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(np.mean(sharpe_ratios), color='red', linestyle='--', label=f'Mean: {np.mean(sharpe_ratios):.3f}')
    ax1.set_xlabel('Sharpe Ratio')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Sharpe Ratio Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Deflated Sharpe distribution
    ax2.hist(deflated_sharpes, bins=10, alpha=0.7, color='green', edgecolor='black')
    ax2.axvline(np.mean(deflated_sharpes), color='red', linestyle='--', label=f'Mean: {np.mean(deflated_sharpes):.3f}')
    ax2.axvline(0.95, color='orange', linestyle=':', label='95% Confidence')
    ax2.set_xlabel('Deflated Sharpe')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Deflated Sharpe Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    # Always save
    charts_dir = os.path.join(RESULTS_DIR, 'charts')
    plot_path = os.path.join(charts_dir, f"quick_results_{datetime.now().strftime('%H%M%S')}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Quick plot saved to: {plot_path}")
    return fig

# =============================================================================
# MAIN EXECUTION FUNCTIONS
# =============================================================================

def run_robust_validation_with_persistence_optimized(df, n_windows=15):
    """Run validation with optimized multiprocessing"""
    
    # Get optimal worker count
    n_workers = get_optimal_worker_count()
    
    # Generate windows
    cv = RobustCrossValidation(df, n_windows=n_windows, min_window_size=15000, test_size=0.2)
    windows = cv.generate_validation_windows()
    
    # Check for existing window results
    existing_results = []
    remaining_windows = []
    
    data_dir = os.path.join(RESULTS_DIR, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    for window in windows:
        window_result_path = os.path.join(data_dir, f"window_{window['window_id']}_result.pkl")
        if os.path.exists(window_result_path):
            try:
                with open(window_result_path, 'rb') as f:
                    result = pickle.load(f)
                existing_results.append(result)
                print(f"Found existing result for window {window['window_id']}")
            except:
                print(f"Corrupted result for window {window['window_id']}, reprocessing...")
                remaining_windows.append(window)
        else:
            remaining_windows.append(window)
    
    print(f"Found {len(existing_results)} existing results, {len(remaining_windows)} windows remaining")
    
    # Process remaining windows with optimized parallel processing
    if remaining_windows:
        print(f"Processing {len(remaining_windows)} remaining windows...")
        
        # Define parameter grid
        param_grid = {
            'volume_threshold': [200, 400, 600, 800, 1000],
            'forecast_horizon': [2, 3, 5, 7],
            'kca_q': [0.00005, 0.0001, 0.00015, 0.0002],
            'velocity_threshold': [0.5, 0.8, 1.0, 1.2],
            'acceleration_threshold': [0.2, 0.4, 0.6],
            'forecast_std_multiplier': [0.6, 0.8, 1.0, 1.2],
            'weak_signal_threshold': [0.1, 0.2, 0.3, 0.4]
        }
        
        # Use optimized parallel processing
        new_results = run_parallel_optimization(remaining_windows, param_grid, n_workers)
        existing_results.extend(new_results)
    
    print(f"Total results: {len(existing_results)}")
    
    # Analyze results
    if existing_results:
        return analyze_optimization_results(existing_results, windows, df)
    else:
        print("No results to analyze")
        return None, None, None

def recover_analysis():
    """Recover analysis results after interruption"""
    
    # Load all window results
    window_results = []
    data_dir = os.path.join(RESULTS_DIR, 'data')
    
    if os.path.exists(data_dir):
        for filename in os.listdir(data_dir):
            if filename.startswith("window_") and filename.endswith("_result.pkl"):
                filepath = os.path.join(data_dir, filename)
                try:
                    with open(filepath, 'rb') as f:
                        window_results.append(pickle.load(f))
                except:
                    print(f"Could not load {filename}")
    
    if window_results:
        print(f"Recovered {len(window_results)} window results")
        
        # Generate windows for analysis (you'll need to load your data first)
        try:
            df = pd.read_csv('BTCUSDT_2025.csv')
            df['Date'] = pd.to_datetime(df['Date'])
            
            cv = RobustCrossValidation(df, n_windows=15, min_window_size=15000, test_size=0.2)
            windows = cv.generate_validation_windows()
            
            # Re-analyze
            results = analyze_optimization_results(window_results, windows, df)
            
            if results:
                window_performances, aggregate_metrics, best_params_str = results
                quick_plot_results(window_performances, "Recovered Analysis Results")
                return results
        except Exception as e:
            print(f"Error during recovery: {e}")
    
    print("No results to recover")
    return None

def run_complete_analysis_optimized(data_file=None):
    """Complete analysis with optimized multiprocessing"""
    
    # Load data
    if data_file is None:
        # Try to find common data file names
        possible_files = ['BTCUSDT_2025.csv', 'BTC_data.csv', 'crypto_data.csv', 'data.csv']
        for file in possible_files:
            if os.path.exists(file):
                data_file = file
                break
        
        if data_file is None:
            print("❌ No data file found. Please specify the path to your data file.")
            return None
    
    print(f"Loading data from: {data_file}")
    try:
        df = pd.read_csv(data_file)
        # Handle different date column names
        date_columns = ['Date', 'date', 'timestamp', 'time']
        date_col = None
        for col in date_columns:
            if col in df.columns:
                date_col = col
                break
        
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col])
            # Rename to 'Date' for consistency
            if date_col != 'Date':
                df = df.rename(columns={date_col: 'Date'})
        else:
            print("❌ No date column found in the data")
            return None
            
        print(f"✅ Loaded {len(df)} records of data")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None
    
    # System info
    print("\n" + "="*50)
    print("SYSTEM INFORMATION")
    print("="*50)
    n_workers = get_optimal_worker_count()
    
    # Run the optimized validation
    print("\nStarting optimized robust validation...")
    print("Using full multiprocessing with optimized resource utilization")
    print("Each window will process multiple parameter combinations in parallel\n")
    
    start_time = time.time()
    results = run_robust_validation_with_persistence_optimized(df, n_windows=15)
    
    total_time = time.time() - start_time
    analysis_time_minutes = total_time / 60
    print(f"\nTotal analysis time: {analysis_time_minutes:.1f} minutes")
    
    if results:
        window_performances, aggregate_metrics, best_params_str = results
        
        # Create quick summary plot
        quick_plot_results(window_performances, "KCA Cross-Validation Results")
        
        # Generate HTML report
        report_generator = HTMLReportGenerator(RESULTS_DIR)
        html_report_path = report_generator.generate_main_report(
            window_performances, aggregate_metrics, best_params_str, analysis_time_minutes
        )
        
        # Print summary
        print("\n" + "="*80)
        print("SUMMARY RESULTS")
        print("="*80)
        print(f"Windows Processed: {len(window_performances)}")
        print(f"Mean Sharpe: {aggregate_metrics['mean_sharpe']:.4f} ± {aggregate_metrics['std_sharpe']:.4f}")
        print(f"Mean Deflated Sharpe: {aggregate_metrics['mean_deflated_sharpe']:.4f}")
        print(f"Sharpe Hit Rate: {aggregate_metrics['sharpe_hit_rate']:.4f}")
        
        # Save final results
        final_output = {
            'timestamp': datetime.now().isoformat(),
            'window_performances': window_performances,
            'aggregate_metrics': aggregate_metrics,
            'best_params': best_params_str,
            'system_info': {
                'cpu_cores': os.cpu_count(),
                'memory_gb': psutil.virtual_memory().total / (1024 ** 3),
                'workers_used': n_workers
            },
            'data_info': {
                'total_records': len(df),
                'date_range': [df['Date'].min().isoformat(), df['Date'].max().isoformat()]
            }
        }
        
        final_path = os.path.join(RESULTS_DIR, 'data', "final_analysis_results.pkl")
        with open(final_path, 'wb') as f:
            pickle.dump(final_output, f)
        
        print(f"\n📁 Final results saved to: {final_path}")
        print(f"📊 HTML report saved to: {html_report_path}")
        print("All results are saved in the local 'kca_results' directory")
        
        # Offer to open the HTML report
        try:
            open_report = input("\nWould you like to open the HTML report in your browser? (y/n): ")
            if open_report.lower() in ['y', 'yes']:
                webbrowser.open('file://' + os.path.abspath(html_report_path))
        except:
            pass
        
        return final_output
    else:
        print("❌ Analysis failed to produce results")
        return None

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("KCA Robust Validation with OPTIMIZED Multiprocessing")
    print("=" * 60)
    
    # Check system resources
    print("Checking system resources...")
    cpu_count = os.cpu_count()
    memory_info = psutil.virtual_memory()
    
    print(f"CPU Cores: {cpu_count}")
    print(f"Total RAM: {memory_info.total / (1024**3):.1f} GB")
    print(f"Available RAM: {memory_info.available / (1024**3):.1f} GB")
    
    # Ask for data file path
    data_file = input("\nEnter the path to your data file (or press Enter for auto-detection): ").strip()
    if data_file == "":
        data_file = None
    
    # Option 1: Fresh start with optimized multiprocessing
    print("\nStarting fresh analysis with optimized multiprocessing...")
    final_results = run_complete_analysis_optimized(data_file)
    
    # Option 2: If interrupted, uncomment this to recover:
    # print("\nRecovering previous analysis...")
    # final_results = recover_analysis()
    
    if final_results:
        print("\n🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
        print(f"Optimal parameters found and saved to local directory")
        print(f"Check {RESULTS_DIR} for all results, charts, and reports")
    else:
        print("\n❌ ANALYSIS FAILED - Check errors above")