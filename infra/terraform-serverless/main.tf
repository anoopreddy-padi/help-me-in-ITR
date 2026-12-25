terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# 1. CloudWatch Log Group (Always Free: 5 GB/month ingestion)
resource "aws_cloudwatch_log_group" "lambda_api" {
  name              = "/aws/lambda/${var.app_name}-api"
  retention_in_days = 7
}

# 2. SSM Parameter Store Standard Tier ($0/month forever vs $0.40/mo for Secrets Manager)
resource "aws_ssm_parameter" "groq_api_key" {
  name        = "/${var.app_name}/groq-api-key"
  description = "Groq API key for help-me-in-ITR LLM synthesis (update via AWS CLI or Console)"
  type        = "SecureString"
  tier        = "Standard"
  value       = "REPLACE_WITH_GROQ_API_KEY"

  lifecycle {
    ignore_changes = [value]
  }
}

# 3. Least-Privilege IAM Role for Lambda
resource "aws_iam_role" "lambda_exec" {
  name = "${var.app_name}-lambda-exec-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "lambda.amazonaws.com"
        }
      }
    ]
  })
}

resource "aws_iam_role_policy_attachment" "lambda_basic_logs" {
  role       = aws_iam_role.lambda_exec.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role_policy" "ssm_read_groq_key" {
  name = "${var.app_name}-ssm-read"
  role = aws_iam_role.lambda_exec.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["ssm:GetParameter"]
        Resource = [aws_ssm_parameter.groq_api_key.arn]
      }
    ]
  })
}

# 4. AWS Lambda Function (Always Free: 1M requests + 400,000 GB-seconds/month)
resource "aws_lambda_function" "api" {
  function_name    = "${var.app_name}-api"
  role             = aws_iam_role.lambda_exec.arn
  handler          = "app.lambda_handler.handler"
  runtime          = "python3.11"
  architectures    = ["x86_64"]
  memory_size      = var.lambda_memory_mb
  timeout          = var.lambda_timeout_sec
  filename         = var.lambda_zip_path
  source_code_hash = filebase64sha256(var.lambda_zip_path)

  environment {
    variables = {
      LLM_PROVIDER           = var.llm_provider
      GROQ_MODEL             = var.groq_model
      SSM_GROQ_API_KEY_PARAM = aws_ssm_parameter.groq_api_key.name
      CORS_ORIGINS           = var.cors_origins
      QDRANT_URL             = ":memory:"
      QDRANT_COLLECTION      = "indian_itr_rules"
      KB_DATA_DIR            = "data/tax_rules"
    }
  }

  depends_on = [
    aws_cloudwatch_log_group.lambda_api,
    aws_iam_role_policy_attachment.lambda_basic_logs,
  ]
}

# 5. Built-in HTTPS Lambda Function URL ($0/month — no API Gateway or ALB cost)
resource "aws_lambda_function_url" "api_url" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "NONE"

  cors {
    allow_credentials = false
    allow_origins     = [var.cors_origins]
    allow_methods     = ["*"]
    allow_headers     = ["*"]
    max_age           = 86400
  }
}

# 6. Zero-Cost Monthly Spend Alert ($1 threshold) when budget_alert_email is provided
resource "aws_budgets_budget" "zero_cost_guardrail" {
  count        = var.budget_alert_email != "" ? 1 : 0
  name         = "${var.app_name}-monthly-budget"
  budget_type  = "COST"
  limit_amount = "1.0"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_alert_email]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.budget_alert_email]
  }
}
