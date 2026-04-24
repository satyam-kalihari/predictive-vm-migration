import boto3

sm = boto3.client('sagemaker', region_name='us-east-1')
name = 'vm-migration-endpoint'

try:
    d = sm.describe_endpoint(EndpointName=name)
    print('EndpointStatus:', d.get('EndpointStatus'))
    print('FailureReason:', d.get('FailureReason'))
except Exception as e:
    print('Error:', e)
