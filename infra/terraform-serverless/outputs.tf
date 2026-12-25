output "lambda_function_url" {
  description = "Public HTTPS endpoint for the help-me-in-ITR FastAPI backend"
  value       = aws_lambda_function_url.api_url.function_url
}

output "lambda_function_name" {
  description = "Deployed AWS Lambda function name"
  value       = aws_lambda_function.api.function_name
}

output "ssm_parameter_name" {
  description = "SSM Parameter Store name where GROQ_API_KEY should be stored"
  value       = aws_ssm_parameter.groq_api_key.name
}

output "cloudwatch_log_group" {
  description = "CloudWatch log group for Lambda execution logs"
  value       = aws_cloudwatch_log_group.lambda_api.name
}
