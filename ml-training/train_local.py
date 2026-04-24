# train_local.py
# Run this instead of launch_training.py
# Trains the Random Forest model LOCALLY on your laptop.
# No SageMaker compute instance needed — zero quota issues.
# After training, it uploads the model to S3 so deploy_endpoint.py can still use it.

import os
import json
import boto3
import pickle
import tarfile
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ── CONFIGURATION — same as launch_training.py ───────────────────────────────
BUCKET_NAME = 'vm-migration-data-satyamkalihari-2026'   # your bucket name
REGION      = 'us-east-1'
LOCAL_DATA_PATH = r'D:\Backend\vm-migration-project\results\training_data.csv'
LOCAL_MODEL_DIR = r'D:\Backend\vm-migration-project\results\local_model'
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

# ── STEP 1: Load data from your local CSV ────────────────────────────────────
print('='*60)
print('STEP 1: Loading training data from local CSV...')
print('='*60)
df = pd.read_csv(LOCAL_DATA_PATH)
# Strip whitespace from column names (in case CSV has leading/trailing spaces)
df.columns = df.columns.str.strip()
print(f'Loaded {df.shape[0]} rows and {df.shape[1]} columns.')
print(df.head(3))

# ── STEP 2: Feature Engineering ──────────────────────────────────────────────
print('\nSTEP 2: Engineering features (lag, delta, rolling avg)...')
df = df.sort_values(['host_id', 'timestamp'])

df['cpu_lag1']  = df.groupby('host_id')['cpu_util'].shift(1).fillna(0)
df['cpu_lag2']  = df.groupby('host_id')['cpu_util'].shift(2).fillna(0)
df['ram_lag1']  = df.groupby('host_id')['ram_util'].shift(1).fillna(0)
df['cpu_delta'] = df['cpu_util'] - df['cpu_lag1']
df['ram_delta'] = df['ram_util'] - df['ram_lag1']
df['cpu_avg3']  = df.groupby('host_id')['cpu_util'].transform(
                      lambda x: x.rolling(3, min_periods=1).mean())

feature_cols = [
    'cpu_util', 'ram_util', 'bw_util', 'vm_count',
    'cpu_lag1', 'cpu_lag2', 'ram_lag1',
    'cpu_delta', 'ram_delta', 'cpu_avg3'
]

X = df[feature_cols].fillna(0)
y = df['is_overloaded']
print(f'Features ready. Class distribution:\n{y.value_counts()}')

# ── STEP 3: Temporal Train/Test Split ────────────────────────────────────────
print('\nSTEP 3: Splitting data (80% train / 20% test, temporal order)...')
split_idx   = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
print(f'Train samples: {len(X_train)} | Test samples: {len(X_test)}')

# ── STEP 4: Scale Features ───────────────────────────────────────────────────
print('\nSTEP 4: Scaling features with StandardScaler...')
scaler          = StandardScaler()
X_train_scaled  = scaler.fit_transform(X_train)
X_test_scaled   = scaler.transform(X_test)

# ── STEP 5: Train Random Forest ──────────────────────────────────────────────
print('\nSTEP 5: Training Random Forest (200 trees)...')
print('This will take 1-3 minutes on your Ryzen 5. Please wait...')
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1      # uses ALL CPU cores on your Ryzen 5
)
model.fit(X_train_scaled, y_train)
print('Training complete!')

# ── STEP 6: Evaluate ─────────────────────────────────────────────────────────
print('\nSTEP 6: Evaluating model on test data...')
y_pred = model.predict(X_test_scaled)
metrics = {
    'accuracy':  round(accuracy_score (y_test, y_pred), 4),
    'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
    'recall':    round(recall_score   (y_test, y_pred, zero_division=0), 4),
    'f1_score':  round(f1_score       (y_test, y_pred, zero_division=0), 4),
}
print('\n' + '='*40)
print('  MODEL PERFORMANCE METRICS')
print('='*40)
for k, v in metrics.items():
    bar = '█' * int(v * 20)
    print(f'  {k:<12}: {v:.4f}  {bar}')
print('='*40)

# Save metrics
with open(os.path.join(LOCAL_MODEL_DIR, 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

# ── STEP 7: Save model artifacts locally ─────────────────────────────────────
print('\nSTEP 7: Saving model artifacts locally...')
with open(os.path.join(LOCAL_MODEL_DIR, 'model.pkl'),       'wb') as f: pickle.dump(model,        f)
with open(os.path.join(LOCAL_MODEL_DIR, 'scaler.pkl'),      'wb') as f: pickle.dump(scaler,       f)
with open(os.path.join(LOCAL_MODEL_DIR, 'feature_cols.json'),'w') as f: json.dump(feature_cols,   f)
print(f'Model saved to: {LOCAL_MODEL_DIR}')

# ── STEP 8: Package into model.tar.gz (SageMaker format) ─────────────────────
print('\nSTEP 8: Packaging model into model.tar.gz for SageMaker...')
tar_path = os.path.join(LOCAL_MODEL_DIR, 'model.tar.gz')
with tarfile.open(tar_path, 'w:gz') as tar:
    for fname in ['model.pkl', 'scaler.pkl', 'feature_cols.json']:
        tar.add(os.path.join(LOCAL_MODEL_DIR, fname), arcname=fname)
print(f'Package created: {tar_path}')

# ── STEP 9: Upload model.tar.gz to S3 ────────────────────────────────────────
print('\nSTEP 9: Uploading model.tar.gz to S3...')
s3 = boto3.client('s3', region_name=REGION)
s3_key = 'model-output/local-training/output/model.tar.gz'
s3.upload_file(tar_path, BUCKET_NAME, s3_key)
s3_model_uri = f's3://{BUCKET_NAME}/{s3_key}'
print(f'Model uploaded to: {s3_model_uri}')

# Save the S3 URI and a fake "job name" so deploy_endpoint.py works unchanged
results_dir = r'D:\Backend\vm-migration-project\results'
with open(os.path.join(results_dir, 'training_job_name.txt'), 'w') as f:
    f.write('local-training')   # deploy_endpoint.py reads this
with open(os.path.join(results_dir, 'model_s3_uri.txt'), 'w') as f:
    f.write(s3_model_uri)

print('\n' + '='*60)
print('  LOCAL TRAINING COMPLETE!')
print('='*60)
print(f'  Accuracy : {metrics["accuracy"]}')
print(f'  F1 Score : {metrics["f1_score"]}')
print(f'  Model S3 : {s3_model_uri}')
print('\nNext step: run  python deploy_endpoint.py')
print('='*60)