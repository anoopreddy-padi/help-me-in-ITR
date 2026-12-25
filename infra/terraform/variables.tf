variable "aws_region" {
  description = "AWS region for ECS deployment"
  type        = string
  default     = "ap-south-1"
}

variable "app_name" {
  description = "Application name prefix for AWS resources"
  type        = string
  default     = "help-me-in-itr"
}

variable "container_image" {
  description = "ECR or Docker Hub image URI for help-me-in-ITR FastAPI container"
  type        = string
  default     = "public.ecr.aws/docker/library/python:3.11-slim"
}

variable "task_cpu" {
  description = "Fargate task CPU units"
  type        = string
  default     = "512"
}

variable "task_memory" {
  description = "Fargate task memory in MiB"
  type        = string
  default     = "1024"
}
