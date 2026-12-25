variable "aws_region" {
  description = "AWS region for serverless deployment"
  type        = string
  default     = "ap-south-1"
}

variable "app_name" {
  description = "Application prefix for AWS resources"
  type        = string
  default     = "help-me-in-itr"
}

variable "lambda_zip_path" {
  description = "Path to the built Lambda deployment zip created by scripts/build_lambda_zip.py"
  type        = string
  default     = "../../dist/lambda_package.zip"
}

variable "lambda_memory_mb" {
  description = "Lambda memory allocation in MB (512 MB gives fast cold starts within Always Free)"
  type        = number
  default     = 512
}

variable "lambda_timeout_sec" {
  description = "Lambda execution timeout in seconds"
  type        = number
  default     = 30
}

variable "llm_provider" {
  description = "Active LLM provider: 'groq' or 'fallback'"
  type        = string
  default     = "fallback"
}

variable "groq_model" {
  description = "Groq model name used when llm_provider = 'groq'"
  type        = string
  default     = "llama-3.3-70b-versatile"
}

variable "cors_origins" {
  description = "Allowed CORS origin for browser clients (e.g., '*' or your GitHub Pages URL)"
  type        = string
  default     = "*"
}

variable "budget_alert_email" {
  description = "Optional email for a $1/month AWS Budgets spend alert (leave empty to skip)"
  type        = string
  default     = ""
}
