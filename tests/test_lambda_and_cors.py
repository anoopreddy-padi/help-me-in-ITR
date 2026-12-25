import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.lambda_handler import handler
from app.main import app


def _make_function_url_event(method: str, path: str, body: dict | None = None) -> dict:
    """Build an AWS Lambda Function URL (HTTP API v2.0) event payload."""
    return {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": path,
        "rawQueryString": "",
        "headers": {
            "content-type": "application/json",
            "host": "localhost",
            "origin": "http://localhost:8000",
        },
        "requestContext": {
            "http": {
                "method": method,
                "path": path,
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "pytest-lambda",
            }
        },
        "body": json.dumps(body) if body is not None else None,
        "isBase64Encoded": False,
    }


def test_cors_headers_on_preflight_and_response() -> None:
    with TestClient(app) as client:
        preflight = client.options(
            "/api/v1/analyze-itr",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "*"


def test_ssm_parameter_resolution_with_env_and_ssm_fallback() -> None:
    direct = Settings(
        groq_api_key="gsk_direct_key",
        ssm_groq_api_key_param="/help-me-in-itr/groq-api-key",
    )
    assert direct.resolve_groq_api_key() == "gsk_direct_key"

    ssm_only = Settings(
        groq_api_key="",
        ssm_groq_api_key_param="/help-me-in-itr/groq-api-key",
    )
    with patch("app.config._fetch_ssm_parameter", return_value="gsk_from_ssm") as mock_fetch:
        assert ssm_only.resolve_groq_api_key() == "gsk_from_ssm"
        mock_fetch.assert_called_once_with("/help-me-in-itr/groq-api-key", "ap-south-1")


def test_lambda_handler_health_and_analyze_itr() -> None:
    health_resp = handler(_make_function_url_event("GET", "/health"), None)
    assert health_resp["statusCode"] == 200
    health_body = json.loads(health_resp["body"])
    assert health_body["status"] == "ok"
    assert health_body["indexed_chunks"] >= 10

    analyze_resp = handler(
        _make_function_url_event(
            "POST",
            "/api/v1/analyze-itr",
            {"is_salaried": True, "gross_salary": 1_200_000, "residential_status": "resident"},
        ),
        None,
    )
    assert analyze_resp["statusCode"] == 200
    analyze_body = json.loads(analyze_resp["body"])
    assert analyze_body["tax_comparison"]["recommended_itr_form"] == "ITR-1"
    assert analyze_body["tax_comparison"]["new_regime"]["total_tax_liability"] == 0.0
