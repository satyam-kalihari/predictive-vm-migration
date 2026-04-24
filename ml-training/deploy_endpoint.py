# deploy_endpoint.py  (updated version — works with local training)
# Run this AFTER train_local.py completes successfully.

import sagemaker
import boto3
import json
import os
import time
from sagemaker.sklearn.model import SKLearnModel
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer
from sagemaker.predictor import Predictor
from botocore.exceptions import ClientError

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
BUCKET_NAME = 'vm-migration-data-satyamkalihari-2026'   # your bucket name
ROLE_ARN    = 'arn:aws:iam::261667560432:role/AmazonSageMaker-ExecutionRole-VM-Project'                  # paste your role ARN here
REGION      = 'us-east-1'
RESULTS_DIR = r'D:\Backend\vm-migration-project\results'
ENDPOINT_NAME = os.getenv('SAGEMAKER_ENDPOINT_NAME', 'vm-migration-endpoint')
# ─────────────────────────────────────────────────────────────────────────────

session = sagemaker.Session(
    boto_session=boto3.Session(region_name=REGION)
)
sagemaker_client = boto3.client('sagemaker', region_name=REGION)


def get_endpoint_status(endpoint_name):
    """Return endpoint status if it exists, else None."""
    try:
        d = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        return d.get('EndpointStatus')
    except ClientError as e:
        if e.response.get('Error', {}).get('Code') == 'ValidationException':
            return None
        raise


def cleanup_failed_endpoint(endpoint_name):
    """Delete a previously failed endpoint so we can redeploy cleanly."""
    try:
        d = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
        status = d.get('EndpointStatus', '')
        if status != 'Failed':
            return

        print(f'Found failed endpoint: {endpoint_name}. Cleaning up...')
        endpoint_config_name = d.get('EndpointConfigName')

        sagemaker_client.delete_endpoint(EndpointName=endpoint_name)

        # Wait briefly for endpoint deletion before deleting endpoint config.
        for _ in range(30):
            try:
                sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
                time.sleep(10)
            except ClientError as e:
                if e.response.get('Error', {}).get('Code') == 'ValidationException':
                    break
                raise

        if endpoint_config_name:
            try:
                sagemaker_client.delete_endpoint_config(EndpointConfigName=endpoint_config_name)
            except ClientError:
                pass

        print('Cleanup complete.')
    except ClientError as e:
        if e.response.get('Error', {}).get('Code') != 'ValidationException':
            raise


def cleanup_stale_resources(endpoint_name):
    """Delete stale endpoint config and model names that can block redeploy."""
    try:
        sagemaker_client.delete_endpoint_config(EndpointConfigName=endpoint_name)
        print(f'Deleted stale endpoint config: {endpoint_name}')
    except ClientError as e:
        if e.response.get('Error', {}).get('Code') != 'ValidationException':
            raise

    try:
        sagemaker_client.delete_model(ModelName=endpoint_name)
        print(f'Deleted stale model: {endpoint_name}')
    except ClientError as e:
        if e.response.get('Error', {}).get('Code') != 'ValidationException':
            raise


# Read model S3 URI saved by train_local.py
model_uri_file = os.path.join(RESULTS_DIR, 'model_s3_uri.txt')
if os.path.exists(model_uri_file):
    with open(model_uri_file) as f:
        model_s3_uri = f.read().strip()
else:
    # Fallback: construct from known path
    model_s3_uri = f's3://{BUCKET_NAME}/model-output/local-training/output/model.tar.gz'

print(f'Deploying model from: {model_s3_uri}')

# Create SageMaker model object pointing to our locally-trained model on S3
model = SKLearnModel(
    model_data    = model_s3_uri,
    role          = ROLE_ARN,
    entry_point   = 'inference.py',   # must be in same folder as this script
    source_dir    = '.',
    framework_version = '1.2-1',
    py_version    = 'py3',
    sagemaker_session = session
)

# Deploy as a real-time inference endpoint
# ml.t2.medium is the smallest and cheapest endpoint instance
print('Deploying endpoint... (this takes 5-8 minutes, please wait)')
existing_status = get_endpoint_status(ENDPOINT_NAME)
if existing_status == 'InService':
    print(f'Endpoint already exists with status: {existing_status}. Reusing existing endpoint...')
    predictor = Predictor(endpoint_name=ENDPOINT_NAME, sagemaker_session=session)
elif existing_status in ('Creating', 'Updating', 'SystemUpdating'):
    print(f'Endpoint is currently {existing_status}. Reusing it for test call...')
    predictor = Predictor(endpoint_name=ENDPOINT_NAME, sagemaker_session=session)
else:
    if existing_status == 'Failed':
        cleanup_failed_endpoint(ENDPOINT_NAME)

    # Only clean stale config/model names when endpoint does not exist.
    cleanup_stale_resources(ENDPOINT_NAME)

    deploy_kwargs = {
        'initial_instance_count': 1,
        'instance_type': 'ml.t2.medium',
        'endpoint_name': ENDPOINT_NAME
    }
    predictor = model.deploy(**deploy_kwargs)

predictor.serializer = JSONSerializer()
predictor.deserializer = JSONDeserializer()

print(f'\n{"="*55}')
print('  ENDPOINT DEPLOYED SUCCESSFULLY!')
print(f'{"="*55}')
print(f'  Endpoint name: {predictor.endpoint_name}')

# Save endpoint name so Java code can read it
with open(os.path.join(RESULTS_DIR, 'endpoint_name.txt'), 'w') as f:
    f.write(predictor.endpoint_name)
print(f'  Endpoint name saved to results/endpoint_name.txt')

# ── QUICK TEST ────────────────────────────────────────────────────────────────
print('\nRunning quick test call...')
test_payload = {
    'features': [75.0, 60.0, 45.0, 6, 70.0, 65.0, 58.0, 5.0, 2.0, 72.0]
}
result = predictor.predict(test_payload)
print(f'  Test input  : CPU=75%, RAM=60%, BW=45%')
print(f'  Test result : {result}')
print('\nEndpoint is live and working!')
print('\n⚠️  REMINDER: Delete the endpoint when done to avoid charges:')
print('   aws sagemaker delete-endpoint --endpoint-name vm-migration-endpoint')
print('='*55)