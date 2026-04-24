# launch_training.py — Run this on YOUR LAPTOP
# It launches a SageMaker training job in the cloud

import sagemaker
from sagemaker.sklearn.estimator import SKLearn
import boto3, time, os
from botocore.exceptions import ClientError

# ── CONFIGURATION — UPDATE THESE VALUES ──────────────────────
BUCKET_NAME  = 'vm-migration-data-satyamkalihari-2026'
ROLE_ARN     = 'arn:aws:iam::261667560432:role/AmazonSageMaker-ExecutionRole-VM-Project'
REGION       = 'us-east-1'
INSTANCE_TYPE = os.getenv('SAGEMAKER_INSTANCE_TYPE', 'ml.t3.medium')
# ─────────────────────────────────────────────────────────────

session = sagemaker.Session(
    boto_session=boto3.Session(region_name=REGION)
)

# S3 path where our training CSV lives
train_data_s3 = f's3://{BUCKET_NAME}/training/'

print(f'Starting SageMaker training job...')
print(f'Data location: {train_data_s3}')
print(f'Instance type: {INSTANCE_TYPE}')

# Create SKLearn estimator
# ml.t3.medium = smallest available SageMaker instance (within free tier limits)
estimator = SKLearn(
    entry_point='train.py',          # our training script
    source_dir='.',                  # folder with train.py and inference.py
    role=ROLE_ARN,
    instance_type=INSTANCE_TYPE,
    instance_count=1,
    framework_version='1.2-1',
    py_version='py3',
    sagemaker_session=session,
    hyperparameters={},
    output_path=f's3://{BUCKET_NAME}/model-output/'
)

# Launch training — this runs in the CLOUD, your laptop can close
try:
    estimator.fit({'train': train_data_s3}, wait=True)
except ClientError as e:
    if e.response.get('Error', {}).get('Code') == 'ResourceLimitExceeded':
        print('\nSageMaker capacity/quota issue for the selected instance type.')
        print('Try again with a different type, for example:')
        print('  $env:SAGEMAKER_INSTANCE_TYPE="ml.m5.large"')
        print('  python launch_training.py')
    raise

print('\n=== Training job complete! ===')
print(f'Model artifacts saved to: s3://{BUCKET_NAME}/model-output/')

# Save the training job name for later reference
job_name = estimator.latest_training_job.name
print(f'Training job name: {job_name}')
with open('../results/training_job_name.txt', 'w') as f:
    f.write(job_name)
print('Job name saved to results/training_job_name.txt')
