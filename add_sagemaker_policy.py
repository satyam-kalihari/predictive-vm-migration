#!/usr/bin/env python3
"""
Add S3 permissions to the SageMaker execution role.
Run this if you have IAM permissions to modify the role.
"""
import boto3
import json

ROLE_NAME = 'AmazonSageMaker-ExecutionRole-VM-Project'
POLICY_NAME = 'SageMaker-S3-Access'
BUCKET_NAME = 'vm-migration-data-satyamkalihari-2026'

policy_document = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Sid": "S3ModelAccess",
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:GetObjectVersion",
                "s3:ListBucket"
            ],
            "Resource": [
                f"arn:aws:s3:::{BUCKET_NAME}",
                f"arn:aws:s3:::{BUCKET_NAME}/*"
            ]
        },
        {
            "Sid": "SageMakerModelOperations",
            "Effect": "Allow",
            "Action": [
                "sagemaker:CreateModel",
                "sagemaker:CreateEndpoint",
                "sagemaker:CreateEndpointConfig",
                "sagemaker:DescribeModel",
                "sagemaker:DescribeEndpoint"
            ],
            "Resource": "*"
        },
        {
            "Sid": "ECRAccess",
            "Effect": "Allow",
            "Action": [
                "ecr:GetAuthorizationToken",
                "ecr:BatchGetImage",
                "ecr:GetDownloadUrlForLayer"
            ],
            "Resource": "*"
        }
    ]
}

try:
    iam = boto3.client('iam')
    print(f'Attaching inline policy "{POLICY_NAME}" to role "{ROLE_NAME}"...')
    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName=POLICY_NAME,
        PolicyDocument=json.dumps(policy_document, indent=2)
    )
    print('✓ Policy attached successfully!')
    print('\nNow try again: python deploy_endpoint.py')
except Exception as e:
    print(f'✗ Error attaching policy: {e}')
    print('\nIf you lack IAM permissions, ask your admin to add this policy to the role manually.')
    print('\nPolicy document:')
    print(json.dumps(policy_document, indent=2))
