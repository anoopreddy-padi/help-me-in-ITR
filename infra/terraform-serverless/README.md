# Zero-Cost AWS Serverless Deployment (`infra/terraform-serverless/`)

Deploys `help-me-in-ITR` on **AWS Always Free** services (\$0/month):

- **AWS Lambda** (Python 3.11, `x86_64`, 512 MB): 1M requests + 400,000 GB-seconds/month Always Free.
- **Lambda Function URL**: Built-in HTTPS endpoint with CORS (\$0/month — no API Gateway or ALB).
- **SSM Parameter Store (Standard Tier, SecureString)**: \$0/month for `GROQ_API_KEY`.
- **CloudWatch Logs (7-day retention)**: 5 GB/month Always Free.
- **AWS Budgets (\$1/month alert)**: Optional email guardrail via `budget_alert_email`.

## Deploy Steps

1. **Build the Linux Lambda zip package** from the repo root:
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_lambda_zip.py
   ```

2. **Initialize and apply Terraform:**
   ```powershell
   cd infra\terraform-serverless
   terraform init
   terraform apply -var="budget_alert_email=you@example.com"
   ```

3. **(Optional) Enable live Groq LLM synthesis:**
   ```powershell
   aws ssm put-parameter --name "/help-me-in-itr/groq-api-key" --type "SecureString" --value "gsk_your_key_here" --overwrite --region ap-south-1
   terraform apply -var="llm_provider=groq" -var="budget_alert_email=you@example.com"
   ```

4. **Verify live endpoint:**
   Open `<lambda_function_url>docs` (Swagger UI) or `<lambda_function_url>health`.

## Tear Down Everything
```powershell
terraform destroy
```
