import boto3
import json

endpoint_name = 'vm-migration-endpoint'
runtime = boto3.client('sagemaker-runtime', region_name='us-east-1')

payload = {
    'features': [75.0, 60.0, 45.0, 6, 70.0, 65.0, 58.0, 5.0, 2.0, 72.0]
}

resp = runtime.invoke_endpoint(
    EndpointName=endpoint_name,
    ContentType='application/json',
    Body=json.dumps(payload).encode('utf-8')
)

print(resp['Body'].read().decode('utf-8'))
