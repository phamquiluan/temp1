"""
Test ADAMAS on Falcon dataset 
Adapts event-based data to univariate time series for ADAMAS.

This script evaluates ADAMAS as a baseline for anomaly detection on the Falcon dataset,
using sample-level evaluation (1-hour windows) 
"""

import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import random
import time
from datetime import timedelta
from tqdm import tqdm
from argparse import ArgumentParser
import warnings
warnings.filterwarnings('ignore')

# Ax framework for Bayesian optimization
from ax.modelbridge.generation_strategy import GenerationStrategy, GenerationStep
from ax.modelbridge.registry import Models
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties
from ax.utils.common.logger import get_logger
from botorch.acquisition.max_value_entropy_search import qMaxValueEntropy

from models import Donut_train, LSTM_train, Transformer_train, Autoencoder_train
from models.Donut import test as Donut_test
from models.LSTM import test as LSTM_test
from models.Transformer import test as Transformer_test
from models.Autoencoder import test as Autoencoder_test
from utils.dataset import UTSDataset

# ============================================================================
# Configuration
# ============================================================================

DATA_PATH = "/Users/luanpham/ws/EventADL/data/falcon/log.csv"
CHECKPOINT = pd.Timestamp('2025-05-21 15:30:00+00:00', tz='UTC')
N_RUNS = 10
TIME_GRANULARITY = '5min'  # Use 5-min for more data points

# Fixed parameters for each model (reasonable defaults from ADAMAS paper)
MODEL_PARAMS = {
    'Donut': {
        'model': 'Donut',
        'win_len': 20,
        'h_dim': 100,
        'z_dim': 20,
        'lr': 1e-3,
        'epoch_cnt': 10,
        'batch_size': 256
    },
    'LSTM': {
        'model': 'LSTM',
        'win_len': 20,
        'z_dim': 64,
        'lr': 1e-3,
        'epoch_cnt': 10,
        'batch_size': 256
    },
    'Transformer': {
        'model': 'Transformer',
        'win_len': 20,
        'h_dim': 64,
        'head_num': 4,
        'layer_num': 2,
        'lr': 1e-3,
        'epoch_cnt': 10,
        'batch_size': 256
    },
    'Autoencoder': {
        'model': 'Autoencoder',
        'win_len': 20,
        'h_dim': 20,
        'e_dim': 100,
        'd_dim': 100,
        'lr': 1e-3,
        'epoch_cnt': 10,
        'batch_size': 256
    }
}

# Parameter search space for Bayesian optimization (adapted for smaller Falcon dataset)
OPTIMIZATION_PARAMS = [
    {
        "name": "model",
        "type": "choice",
        "values": ["Donut", "LSTM", "Transformer", "Autoencoder"],
        "dependents": {
            "Donut": ["lr_Donut", "win_len_Donut", "h_dim_Donut", "z_dim_Donut",
                      "batch_size_Donut", "epoch_cnt_Donut"],
            "LSTM": ["lr_LSTM", "win_len_LSTM", "z_dim_LSTM",
                     "batch_size_LSTM", "epoch_cnt_LSTM"],
            "Transformer": ["lr_Transformer", "win_len_Transformer", "h_dim_Transformer",
                           "head_num_Transformer", "layer_num_Transformer",
                           "batch_size_Transformer", "epoch_cnt_Transformer"],
            "Autoencoder": ["lr_Autoencoder", "win_len_Autoencoder", "h_dim_Autoencoder",
                           "e_dim_Autoencoder", "d_dim_Autoencoder",
                           "batch_size_Autoencoder", "epoch_cnt_Autoencoder"]
        },
    },
    # Donut params
    {"name": "lr_Donut", "type": "range", "bounds": [1e-5, 1e-2], "log_scale": True},
    {"name": "win_len_Donut", "type": "range", "bounds": [10, 50]},
    {"name": "h_dim_Donut", "type": "range", "bounds": [20, 200]},
    {"name": "z_dim_Donut", "type": "range", "bounds": [4, 50]},
    {"name": "batch_size_Donut", "type": "range", "bounds": [64, 512]},
    {"name": "epoch_cnt_Donut", "type": "range", "bounds": [5, 20]},
    # LSTM params
    {"name": "lr_LSTM", "type": "range", "bounds": [1e-5, 1e-2], "log_scale": True},
    {"name": "win_len_LSTM", "type": "range", "bounds": [10, 50]},
    {"name": "z_dim_LSTM", "type": "range", "bounds": [32, 128]},
    {"name": "batch_size_LSTM", "type": "range", "bounds": [64, 512]},
    {"name": "epoch_cnt_LSTM", "type": "range", "bounds": [5, 20]},
    # Transformer params
    {"name": "lr_Transformer", "type": "range", "bounds": [1e-5, 1e-2], "log_scale": True},
    {"name": "win_len_Transformer", "type": "range", "bounds": [10, 50]},
    {"name": "h_dim_Transformer", "type": "range", "bounds": [32, 128]},
    {"name": "head_num_Transformer", "type": "range", "bounds": [1, 8]},
    {"name": "layer_num_Transformer", "type": "range", "bounds": [1, 4]},
    {"name": "batch_size_Transformer", "type": "range", "bounds": [64, 512]},
    {"name": "epoch_cnt_Transformer", "type": "range", "bounds": [5, 20]},
    # Autoencoder params
    {"name": "lr_Autoencoder", "type": "range", "bounds": [1e-5, 1e-2], "log_scale": True},
    {"name": "win_len_Autoencoder", "type": "range", "bounds": [10, 50]},
    {"name": "h_dim_Autoencoder", "type": "range", "bounds": [10, 50]},
    {"name": "e_dim_Autoencoder", "type": "range", "bounds": [50, 150]},
    {"name": "d_dim_Autoencoder", "type": "range", "bounds": [50, 150]},
    {"name": "batch_size_Autoencoder", "type": "range", "bounds": [64, 512]},
    {"name": "epoch_cnt_Autoencoder", "type": "range", "bounds": [5, 20]},
]

# Fault windows from EventADL test_ad_falcon.py
FAULT_TIMES = [
    # fault a2 - d getbucketacl
    pd.Timestamp('2025-05-22 12:20:00+00:00'),
    pd.Timestamp('2025-05-22 12:25:00+00:00'),
    pd.Timestamp('2025-05-22 12:30:00+00:00'),
    pd.Timestamp('2025-05-22 12:35:00+00:00'),
    pd.Timestamp('2025-05-22 12:40:00+00:00'),
    # fault a3 - create s3 bucket
    pd.Timestamp('2025-05-22 16:55:00+00:00'),
    pd.Timestamp('2025-05-22 17:00:00+00:00'),
    pd.Timestamp('2025-05-22 17:05:00+00:00'),
    pd.Timestamp('2025-05-22 17:10:00+00:00'),
    pd.Timestamp('2025-05-22 17:15:00+00:00'),
    # cre lots of s3 bucket / del lots of s3 bucket
    pd.Timestamp('2025-05-22 19:20:00+00:00'),
    pd.Timestamp('2025-05-22 19:25:00+00:00'),
    pd.Timestamp('2025-05-22 19:30:00+00:00'),
    pd.Timestamp('2025-05-22 19:35:00+00:00'),
    pd.Timestamp('2025-05-22 19:40:00+00:00'),
    # EC2 Creation [readonly]
    pd.Timestamp('2025-05-23 13:20:00+00:00'),
    pd.Timestamp('2025-05-23 13:25:00+00:00'),
    pd.Timestamp('2025-05-23 13:30:00+00:00'),
    pd.Timestamp('2025-05-23 13:35:00+00:00'),
    pd.Timestamp('2025-05-23 13:40:00+00:00'),
    # EC2 Cre / EC2 Del
    pd.Timestamp('2025-05-23 14:15:00+00:00'),
    pd.Timestamp('2025-05-23 14:20:00+00:00'),
    pd.Timestamp('2025-05-23 14:25:00+00:00'),
    pd.Timestamp('2025-05-23 14:30:00+00:00'),
    pd.Timestamp('2025-05-23 14:35:00+00:00'),
    # EC2 Cre Other Region [a7]
    pd.Timestamp('2025-05-26 14:00:00+00:00'),
    pd.Timestamp('2025-05-26 14:05:00+00:00'),
    pd.Timestamp('2025-05-26 14:10:00+00:00'),
    pd.Timestamp('2025-05-26 14:15:00+00:00'),
    pd.Timestamp('2025-05-26 14:20:00+00:00'),
    # Cross-Account Access Denied
    pd.Timestamp('2025-05-27 15:20:00+00:00'),
]

# Normal test period (May 28 - June 3)
NORMAL_START = pd.Timestamp('2025-05-28 00:00:00+00:00')
NORMAL_END = pd.Timestamp('2025-06-03 00:00:00+00:00')


# ============================================================================
# Helper Functions
# ============================================================================

def setup_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def get_device():
    """Get available device."""
    if torch.cuda.is_available():
        return "cuda:0"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def process_event_data(df, granularity='5min'):
    """
    Convert event data to univariate time series.
    Aggregates event counts per time interval.
    """
    df = df.copy()
    df['time'] = df['eventTime'].dt.floor(granularity)

    # Count events per time interval
    counts = df.groupby('time').size().reset_index(name='count')
    counts.set_index('time', inplace=True)

    # Fill missing intervals with 0
    full_index = pd.date_range(
        start=counts.index.min(),
        end=counts.index.max(),
        freq=granularity,
        tz='UTC'
    )
    counts = counts.reindex(full_index, fill_value=0)

    return counts['count'].values


def create_train_test_data(df, checkpoint, granularity='5min'):
    """
    Create train and test datasets from event data.
    Training: baseline period (before checkpoint), label=0
    """
    df = df.copy()
    df['time'] = df['eventTime'].dt.floor(granularity)

    # Training data: before checkpoint
    train_df = df[df['eventTime'] < checkpoint]
    train_counts = train_df.groupby('time').size()

    # Fill missing intervals
    if len(train_counts) > 0:
        full_index = pd.date_range(
            start=train_counts.index.min(),
            end=train_counts.index.max(),
            freq=granularity,
            tz='UTC'
        )
        train_counts = train_counts.reindex(full_index, fill_value=0)

    train_values = train_counts.values.astype(np.float64)
    train_labels = np.zeros(len(train_values))  # All normal

    return train_values, train_labels, train_counts.index


def get_window_data(df, start_time, end_time, granularity='5min'):
    """Extract time series data for a specific window."""
    df = df.copy()
    df['time'] = df['eventTime'].dt.floor(granularity)

    window_df = df[(df['eventTime'] > start_time) & (df['eventTime'] <= end_time)]
    window_counts = window_df.groupby('time').size()

    if len(window_counts) == 0:
        return np.array([0.0])

    # Fill missing intervals within window
    full_index = pd.date_range(
        start=start_time,
        end=end_time,
        freq=granularity,
        tz='UTC'
    )
    window_counts = window_counts.reindex(full_index, fill_value=0)

    return window_counts.values.astype(np.float64)


def train_model(model_name, params, train_dataloader, device):
    """Train ADAMAS model."""
    if model_name == "Donut":
        return Donut_train(params, train_dataloader, device)
    elif model_name == "LSTM":
        return LSTM_train(params, train_dataloader, device)
    elif model_name == "Transformer":
        return Transformer_train(params, train_dataloader, device)
    elif model_name == "Autoencoder":
        return Autoencoder_train(params, train_dataloader, device)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def test_model(model_name, model, test_dataloader, device):
    """Test ADAMAS model and get anomaly scores using simple inference."""
    model.eval()
    raw_seqs = []
    est_seqs = []
    labels_list = []

    with torch.no_grad():
        for x, y in test_dataloader:
            x = x.to(device)
            if model_name == "Donut":
                # Donut's forward returns (x_reconst, mu, log_var)
                x_pred, _, _ = model(x)
            elif model_name == "LSTM":
                x_input = x.view(-1, 1, model.win_len)
                x_pred = model(x_input)
            elif model_name == "Transformer":
                x_input = x.unsqueeze(1)
                x_pred = model(x_input)
            elif model_name == "Autoencoder":
                x_input = x.view(-1, 1, model.win_len)
                x_pred = model(x_input)
            else:
                raise ValueError(f"Unknown model: {model_name}")

            raw_seqs.append(x.squeeze().cpu().numpy())
            est_seqs.append(x_pred.squeeze().cpu().numpy())
            labels_list.append(y.numpy())

    if len(raw_seqs) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    raw_seq = np.vstack(raw_seqs) if raw_seqs[0].ndim > 0 else np.concatenate(raw_seqs)
    est_seq = np.vstack(est_seqs) if est_seqs[0].ndim > 0 else np.concatenate(est_seqs)
    labels = np.concatenate(labels_list)

    # Ensure 2D arrays for score calculation
    if raw_seq.ndim == 1:
        raw_seq = raw_seq.reshape(-1, 1)
        est_seq = est_seq.reshape(-1, 1)

    anomaly_scores = np.mean(np.abs(raw_seq - est_seq), axis=1)

    return raw_seq, est_seq, anomaly_scores, labels


def detect_window_anomaly(model, model_name, window_data, params, device):
    """
    Detect if a window contains anomalies using ADAMAS model.
    Returns max anomaly score and all scores.
    """
    if len(window_data) < params['win_len']:
        # Not enough data points, pad with mean
        mean_val = window_data.mean() if len(window_data) > 0 else 0
        window_data = np.pad(window_data, (0, params['win_len'] - len(window_data)),
                           constant_values=mean_val)

    # Create test dataset
    test_labels = np.zeros(len(window_data))  # Dummy labels
    test_dataset = UTSDataset(window_data, test_labels, win_len=params['win_len'], minmax=True)

    if len(test_dataset) == 0:
        return 0.0, np.array([0.0])

    test_dataloader = DataLoader(test_dataset, batch_size=256, shuffle=False, drop_last=False)

    try:
        x_raw, x_est, anomaly_scores, _ = test_model(model_name, model, test_dataloader, device)

        if anomaly_scores is None or len(anomaly_scores) == 0:
            # Compute from reconstruction error
            anomaly_scores = np.mean(np.abs(x_raw - x_est), axis=1)

        max_score = np.max(anomaly_scores)
        return max_score, anomaly_scores
    except Exception as e:
        print(f"Error in detection: {e}")
        return 0.0, np.array([0.0])


# ============================================================================
# Bayesian Optimization Functions
# ============================================================================

def optimize_loop_falcon(params, df, device):
    """
    Run one trial of optimization with given params.
    This function is called by the Ax optimization framework.

    Args:
        params: Hyperparameters from Ax (with model-suffixed names)
        df: Event dataframe
        device: torch device

    Returns:
        Dict with metrics in Ax format: {'metric': (value, sem)}
        Also includes 'runtime' key with timing info
    """
    model_name = params.get("model")

    # Clean params: remove _ModelName suffix
    clean_params = {}
    for key, value in params.items():
        if key == "model":
            clean_params[key] = value
        elif f"_{model_name}" in key:
            clean_key = key.replace(f"_{model_name}", "")
            clean_params[clean_key] = value

    # Ensure integer types for certain params
    for int_key in ['win_len', 'h_dim', 'z_dim', 'e_dim', 'd_dim',
                    'batch_size', 'epoch_cnt', 'head_num', 'layer_num']:
        if int_key in clean_params:
            clean_params[int_key] = int(clean_params[int_key])

    # Start total timing
    total_start = time.time()

    # Prepare training data
    train_values, train_labels, _ = create_train_test_data(
        df, CHECKPOINT, granularity=TIME_GRANULARITY)

    if len(train_values) < clean_params['win_len'] * 2:
        # Not enough data, return poor metrics
        return {
            'precision': (0.0, 0.0),
            'recall': (0.0, 0.0),
            'f1': (0.0, 0.0),
            'runtime': 0.0
        }

    # Create dataset and train
    train_dataset = UTSDataset(train_values, train_labels,
                               win_len=clean_params['win_len'], minmax=True)
    train_dataloader = DataLoader(train_dataset,
                                  batch_size=clean_params['batch_size'],
                                  shuffle=True, drop_last=False)

    # Training time
    train_start = time.time()
    model = train_model(model_name, clean_params, train_dataloader, device)
    train_time = time.time() - train_start

    # Get threshold from training data
    train_test_loader = DataLoader(train_dataset, batch_size=256, shuffle=False)
    _, _, train_scores, _ = test_model(model_name, model, train_test_loader, device)

    if train_scores is None or len(train_scores) == 0:
        return {
            'precision': (0.0, 0.0),
            'recall': (0.0, 0.0),
            'f1': (0.0, 0.0),
            'runtime': time.time() - total_start
        }

    threshold = np.percentile(train_scores, 99)

    # Inference time (detection on fault and normal windows)
    inference_start = time.time()

    # Evaluate on fault windows
    tp = 0
    for fault_start in FAULT_TIMES:
        fault_end = fault_start + timedelta(hours=1)
        window_data = get_window_data(df, fault_start, fault_end,
                                      granularity=TIME_GRANULARITY)
        max_score, _ = detect_window_anomaly(model, model_name, window_data,
                                             clean_params, device)
        if max_score > threshold:
            tp += 1

    # Evaluate on normal windows
    fp = 0
    normal_range = pd.date_range(NORMAL_START, NORMAL_END, freq='1H')
    for start in normal_range:
        end = start + timedelta(hours=1)
        window_data = get_window_data(df, start, end, granularity=TIME_GRANULARITY)
        if len(window_data) == 0 or window_data.sum() == 0:
            continue
        max_score, _ = detect_window_anomaly(model, model_name, window_data,
                                             clean_params, device)
        if max_score > threshold:
            fp += 1

    inference_time = time.time() - inference_start
    total_time = time.time() - total_start

    # Calculate metrics
    n_fault = len(FAULT_TIMES)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / n_fault if n_fault > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Return in Ax format: (value, SEM)
    return {
        'precision': (precision, 0.0),
        'recall': (recall, 0.0),
        'f1': (f1, 0.0),
        'runtime': total_time,
        'train_time': train_time,
        'inference_time': inference_time
    }


def run_optimization(df, device, n_trials=10):
    """
    Run Bayesian optimization to find best hyperparameters.

    Args:
        df: Event dataframe
        device: torch device
        n_trials: Number of optimization trials

    Returns:
        Best parameters found, final evaluation results, and runtime statistics
    """
    logger = get_logger(name="ADAMAS_Optimization")

    # Create generation strategy: Sobol for exploration, then Bayesian optimization
    gs = GenerationStrategy(
        steps=[
            GenerationStep(
                model=Models.SOBOL,
                num_trials=3,
                min_trials_observed=3,
                max_parallelism=5,
            ),
            GenerationStep(
                model=Models.BOTORCH_MODULAR,
                num_trials=-1,
                model_kwargs={
                    "botorch_acqf_class": qMaxValueEntropy,
                },
            ),
        ]
    )

    ax_client = AxClient(generation_strategy=gs)
    ax_client.create_experiment(
        name="ADAMAS_Falcon_Optimization",
        parameters=OPTIMIZATION_PARAMS,
        objectives={
            "f1": ObjectiveProperties(minimize=False),  # Maximize F1
        },
        tracking_metric_names=["precision", "recall", "f1"]
    )

    logger.info(f"Starting Bayesian optimization with {n_trials} trials")

    best_f1 = -1
    best_trial = None
    all_runtimes = []

    for i in range(n_trials):
        params, trial_idx = ax_client.get_next_trial()
        logger.info(f"Trial {i+1}/{n_trials}: Testing {params.get('model')} model")

        result = optimize_loop_falcon(params, df, device)

        # Extract only Ax-compatible metrics for complete_trial
        ax_metrics = {
            'precision': result['precision'],
            'recall': result['recall'],
            'f1': result['f1']
        }
        ax_client.complete_trial(trial_idx, raw_data=ax_metrics)

        # Track runtime
        runtime = result.get('runtime', 0.0)
        all_runtimes.append(runtime)

        f1_value = result['f1'][0]
        if f1_value > best_f1:
            best_f1 = f1_value
            best_trial = {
                'params': params,
                'result': result
            }

        logger.info(f"  F1: {f1_value:.4f}, Precision: {result['precision'][0]:.4f}, "
                   f"Recall: {result['recall'][0]:.4f}, Runtime: {runtime:.3f}s")

    # Get best parameters
    best_params, _ = ax_client.get_best_parameters()

    # Runtime statistics
    runtime_stats = {
        'mean': np.mean(all_runtimes),
        'std': np.std(all_runtimes),
        'all': all_runtimes
    }

    return best_params, best_trial, runtime_stats


# ============================================================================
# Main Evaluation
# ============================================================================

def run_evaluation(model_name, seed, df, device):
    """Run single evaluation with a specific model and seed."""
    setup_seed(seed)
    params = MODEL_PARAMS[model_name].copy()

    # Start total timing
    total_start = time.time()

    # Prepare training data
    train_values, train_labels, train_index = create_train_test_data(
        df, CHECKPOINT, granularity=TIME_GRANULARITY
    )

    if len(train_values) < params['win_len'] * 2:
        print(f"Warning: Not enough training data. Got {len(train_values)}, need at least {params['win_len'] * 2}")
        return None

    # Create training dataset and dataloader
    train_dataset = UTSDataset(train_values, train_labels, win_len=params['win_len'], minmax=True)
    train_dataloader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True, drop_last=False)

    # Train model (with timing)
    train_start = time.time()
    model = train_model(model_name, params, train_dataloader, device)
    train_time = time.time() - train_start

    # Collect all anomaly scores from training data to determine threshold
    train_test_dataloader = DataLoader(train_dataset, batch_size=256, shuffle=False, drop_last=False)
    x_raw, x_est, train_scores, _ = test_model(model_name, model, train_test_dataloader, device)

    if train_scores is None or len(train_scores) == 0:
        train_scores = np.mean(np.abs(x_raw - x_est), axis=1)

    # Set threshold at 99th percentile of training scores
    threshold = np.percentile(train_scores, 99)

    # Inference time (detection on fault and normal windows)
    inference_start = time.time()

    # Test on fault windows
    tp = 0
    for fault_start in FAULT_TIMES:
        fault_end = fault_start + timedelta(hours=1)
        window_data = get_window_data(df, fault_start, fault_end, granularity=TIME_GRANULARITY)

        max_score, _ = detect_window_anomaly(model, model_name, window_data, params, device)
        if max_score > threshold:
            tp += 1

    # Test on normal windows
    fp = 0
    normal_range = pd.date_range(NORMAL_START, NORMAL_END, freq='1H')
    for start in normal_range:
        end = start + timedelta(hours=1)
        window_data = get_window_data(df, start, end, granularity=TIME_GRANULARITY)

        if len(window_data) == 0 or window_data.sum() == 0:
            continue  # Skip empty windows

        max_score, _ = detect_window_anomaly(model, model_name, window_data, params, device)
        if max_score > threshold:
            fp += 1

    inference_time = time.time() - inference_start
    total_time = time.time() - total_start

    # Calculate metrics
    n_fault = len(FAULT_TIMES)
    n_normal = len(normal_range)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / n_fault if n_fault > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'n_fault': n_fault,
        'n_normal': n_normal,
        'runtime': total_time,
        'train_time': train_time,
        'inference_time': inference_time
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="all",
                       choices=["Donut", "LSTM", "Transformer", "Autoencoder", "all"],
                       help="Model to test")
    parser.add_argument("--runs", type=int, default=N_RUNS, help="Number of runs")
    parser.add_argument("--optimize", action="store_true",
                       help="Enable Bayesian optimization to find best hyperparameters")
    parser.add_argument("--trials", type=int, default=10,
                       help="Number of optimization trials (default: 10)")
    args = parser.parse_args()

    print("=" * 60)
    print("ADAMAS Evaluation on Falcon Dataset")
    print("=" * 60)

    # Load data
    print(f"\nLoading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH, parse_dates=['eventTime'])
    print(f"Loaded {len(df)} events")

    device = get_device()
    print(f"Using device: {device}")

    # Run Bayesian optimization if --optimize flag is set
    if args.optimize:
        print(f"\n{'='*60}")
        print("Running Bayesian Optimization")
        print(f"{'='*60}")
        print(f"Number of trials: {args.trials}")

        best_params, best_trial, runtime_stats = run_optimization(df, device, n_trials=args.trials)

        print(f"\n{'='*60}")
        print("OPTIMIZATION RESULTS")
        print(f"{'='*60}")
        print(f"\nBest Model: {best_params.get('model')}")
        print(f"\nBest Hyperparameters:")
        for key, value in best_params.items():
            print(f"  {key}: {value}")

        if best_trial:
            p = best_trial['result']['precision'][0]
            r = best_trial['result']['recall'][0]
            f1 = best_trial['result']['f1'][0]
            best_runtime = best_trial['result'].get('runtime', 0.0)

            print(f"\nBest Trial Results:")
            print(f"  Precision: {p:.4f}")
            print(f"  Recall:    {r:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  Runtime:   {best_runtime:.3f}s")

            print(f"\nRuntime Statistics (across {len(runtime_stats['all'])} trials):")
            print(f"  Mean: {runtime_stats['mean']:.3f}s")
            print(f"  Std:  {runtime_stats['std']:.2f}s")

            print(f"\nFor Table (exp-ad.tex) - Falcon column:")
            print(f"{p:.2f}±0.00 & {r:.2f}±0.00 & {f1:.2f}±0.00")

            print(f"\nFor Table (tab:rq3-runtime-split) - Falcon column:")
            print(f"ADAMAS & {runtime_stats['mean']:.3f}±{runtime_stats['std']:.2f}")
        return

    # Regular evaluation with fixed parameters
    # Determine which models to test
    if args.model == "all":
        models_to_test = list(MODEL_PARAMS.keys())
    else:
        models_to_test = [args.model]

    best_results = {'precision': [], 'recall': [], 'f1': [], 'runtime': []}
    best_model = None
    best_f1 = -1

    for model_name in models_to_test:
        print(f"\n{'='*60}")
        print(f"Testing {model_name}")
        print(f"{'='*60}")

        results = {'precision': [], 'recall': [], 'f1': [], 'runtime': []}

        for run in tqdm(range(args.runs), desc=f"{model_name} runs"):
            seed = 2024 + run
            result = run_evaluation(model_name, seed, df, device)

            if result is not None:
                results['precision'].append(result['precision'])
                results['recall'].append(result['recall'])
                results['f1'].append(result['f1'])
                results['runtime'].append(result['runtime'])

        if len(results['f1']) > 0:
            mean_f1 = np.mean(results['f1'])
            print(f"\n{model_name} Results:")
            print(f"  Precision: {np.mean(results['precision']):.2f} +/- {np.std(results['precision']):.2f}")
            print(f"  Recall:    {np.mean(results['recall']):.2f} +/- {np.std(results['recall']):.2f}")
            print(f"  F1-Score:  {mean_f1:.2f} +/- {np.std(results['f1']):.2f}")
            print(f"  Runtime:   {np.mean(results['runtime']):.3f}s +/- {np.std(results['runtime']):.2f}s")

            if mean_f1 > best_f1:
                best_f1 = mean_f1
                best_model = model_name
                best_results = results.copy()

    # Print best results (for table)
    print("\n" + "=" * 60)
    print(f"BEST MODEL: {best_model}")
    print("=" * 60)
    print(f"\nFor Table (exp-ad.tex):")
    print(f"ADAMAS & {np.mean(best_results['precision']):.2f}±{np.std(best_results['precision']):.2f} & "
          f"{np.mean(best_results['recall']):.2f}±{np.std(best_results['recall']):.2f} & "
          f"{np.mean(best_results['f1']):.2f}±{np.std(best_results['f1']):.2f}")

    print(f"\nFor Table (tab:rq3-runtime-split) - Falcon column:")
    print(f"ADAMAS & {np.mean(best_results['runtime']):.3f}±{np.std(best_results['runtime']):.2f}")


if __name__ == "__main__":
    main()
