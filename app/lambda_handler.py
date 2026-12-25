"""AWS Lambda entrypoint wrapping FastAPI with Mangum for Lambda Function URLs."""

from mangum import Mangum

from app.main import app

handler = Mangum(app, lifespan="on")
