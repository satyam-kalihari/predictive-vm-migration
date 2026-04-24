#!/usr/bin/env python3
"""Check SageMaker endpoint deployment status."""
import boto3

sm = boto3.client('sagemaker', region_name='us-east-1')

print('Checking for vm-migration endpoints...\n')
try:
    response = sm.list_endpoints(NameContains='vm-migration')
    endpoints = response.get('Endpoints', [])
    
    if not endpoints:
        print('No endpoints found with "vm-migration" in the name.')
        print('Endpoint deployment may still be in progress or may have failed.')
    else:
        for ep in endpoints:
            name = ep['EndpointName']
            status = ep['EndpointStatus']
            created = ep['CreationTime']
            modified = ep['LastModifiedTime']
            print(f'Endpoint: {name}')
            print(f'  Status: {status}')
            print(f'  Created: {created}')
            print(f'  Modified: {modified}')
            
            if status == 'Creating':
                print('  ⏳ Still deploying... this can take 10-15 minutes.')
            elif status == 'InService':
                print('  ✓ Deployment complete! Endpoint is live.')
            elif status == 'Failed':
                print('  ✗ Deployment failed. Check CloudWatch logs.')
                
except Exception as e:
    print(f'Error querying endpoints: {e}')
    print('Check your AWS credentials and permissions.')
