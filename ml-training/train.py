# train.py — This script runs on AWS SageMaker (not your laptop)
# SageMaker automatically sets SM_CHANNEL_TRAIN and SM_MODEL_DIR env variables

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import pickle
import json

def train(args):
    print('=== Loading training data from S3 channel ===')
    # SageMaker downloads S3 data to this path automatically
    data_path = os.path.join(args.train_data, 'training_data.csv')
    df = pd.read_csv(data_path)
    print(f'Data loaded: {df.shape[0]} rows, {df.shape[1]} columns')
    print(df.describe())

    # ── FEATURE ENGINEERING ──────────────────────────────────────
    # Add lag features: what was the CPU 1 and 2 ticks ago?
    df = df.sort_values(['host_id', 'timestamp'])
    df['cpu_lag1'] = df.groupby('host_id')['cpu_util'].shift(1).fillna(0)
    df['cpu_lag2'] = df.groupby('host_id')['cpu_util'].shift(2).fillna(0)
    df['ram_lag1'] = df.groupby('host_id')['ram_util'].shift(1).fillna(0)
    # Rate of change: how fast is CPU rising?
    df['cpu_delta'] = df['cpu_util'] - df['cpu_lag1']
    df['ram_delta'] = df['ram_util'] - df['ram_lag1']
    # Rolling average over last 3 readings
    df['cpu_avg3'] = df.groupby('host_id')['cpu_util'].transform(
                        lambda x: x.rolling(3, min_periods=1).mean())

    # ── PREPARE FEATURES AND LABEL ───────────────────────────────
    feature_cols = [
        'cpu_util', 'ram_util', 'bw_util', 'vm_count',
        'cpu_lag1', 'cpu_lag2', 'ram_lag1',
        'cpu_delta', 'ram_delta', 'cpu_avg3'
    ]
    X = df[feature_cols].fillna(0)
    y = df['is_overloaded']

    # ── TRAIN / TEST SPLIT (temporal — do NOT shuffle) ───────────
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # ── SCALE FEATURES ───────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ── TRAIN RANDOM FOREST ──────────────────────────────────────
    print('Training Random Forest...')
    model = RandomForestClassifier(
        n_estimators=200,     # 200 decision trees
        max_depth=15,         # max depth of each tree
        min_samples_split=5,
        random_state=42,      # reproducibility
        n_jobs=-1             # use all CPU cores
    )
    model.fit(X_train_scaled, y_train)

    # ── EVALUATE ─────────────────────────────────────────────────
    y_pred = model.predict(X_test_scaled)
    metrics = {
        'accuracy':  round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),
        'f1_score':  round(f1_score(y_test, y_pred, zero_division=0), 4),
    }
    print('\n=== MODEL PERFORMANCE ===')
    for k, v in metrics.items():
        print(f'  {k}: {v}')

    # ── SAVE MODEL + SCALER + METRICS ────────────────────────────
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)
    with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(model_dir, 'feature_cols.json'), 'w') as f:
        json.dump(feature_cols, f)
    print(f'Model saved to {model_dir}')
    print('=== Training Complete! ===')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data', type=str,
                        default=os.environ.get('SM_CHANNEL_TRAIN', '.'))
    parser.add_argument('--model_dir',  type=str,
                        default=os.environ.get('SM_MODEL_DIR', './model'))
    train(parser.parse_args())
