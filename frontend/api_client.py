"""HTTP-only API client for communicating with the FinSight FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIClientError(Exception):
    """Base error raised by ``FinSightAPIClient``."""


class APIConnectionError(APIClientError):
    """Raised when the FastAPI backend cannot be reached or times out."""


class APIValidationError(APIClientError):
    """Raised when the backend rejects a request with HTTP 422."""


class ResearchVisionDisabledError(APIClientError):
    """Raised when ``include_vision_gradcam=True`` hits a lean backend (HTTP 503)."""


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict) and "detail" in body:
            detail = body["detail"]
            if isinstance(detail, list) and detail:
                first = detail[0]
                if isinstance(first, dict) and "msg" in first:
                    return str(first["msg"])
            return str(detail)
    except Exception:
        pass
    return response.text.strip() or f"HTTP {response.status_code}"


class FinSightAPIClient:
    """Typed HTTP client wrapping FinSight FastAPI endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        resolved = (
            base_url if base_url is not None else os.getenv("API_BASE_URL", "http://localhost:8000")
        )
        self.base_url = resolved.rstrip("/")
        self.timeout = float(timeout)
        self._injected_client = client

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            if self._injected_client is not None:
                response = self._injected_client.request(method, url, json=json_body)
            else:
                with httpx.Client(timeout=self.timeout) as http_client:
                    response = http_client.request(method, url, json=json_body)
        except httpx.RequestError as exc:
            raise APIConnectionError(
                f"Unable to reach FinSight API at {self.base_url}: {exc}"
            ) from exc

        if response.status_code == 422:
            raise APIValidationError(f"Validation error (422): {_extract_error_detail(response)}")
        if response.status_code == 503:
            detail = _extract_error_detail(response)
            if "research vision" in detail.lower() or "enable_research_vision" in detail.lower():
                raise ResearchVisionDisabledError(detail)
            raise APIClientError(f"Service unavailable (503): {detail}")
        if response.status_code >= 400:
            raise APIClientError(
                f"API request failed ({response.status_code}): {_extract_error_detail(response)}"
            )

        payload = response.json()
        if not isinstance(payload, dict):
            raise APIClientError(f"Expected JSON object from {path}, got {type(payload).__name__}")
        return payload

    def health(self) -> dict[str, Any]:
        """Call ``GET /health``."""
        return self._request("GET", "/health")

    def predict(
        self,
        prices: list[float],
        *,
        ticker: str | None = None,
        include_vision_gradcam: bool = False,
        top_k_features: int = 5,
    ) -> dict[str, Any]:
        """Call ``POST /predict``."""
        body: dict[str, Any] = {
            "prices": prices,
            "include_vision_gradcam": include_vision_gradcam,
            "top_k_features": top_k_features,
        }
        if ticker:
            body["ticker"] = ticker
        return self._request("POST", "/predict", json_body=body)

    def encode(
        self,
        prices: list[float],
        *,
        mode: str = "both_shock",
        include_image: bool = True,
    ) -> dict[str, Any]:
        """Call ``POST /encode``."""
        return self._request(
            "POST",
            "/encode",
            json_body={"prices": prices, "mode": mode, "include_image": include_image},
        )

    def metrics(self) -> dict[str, Any]:
        """Call ``GET /metrics``."""
        return self._request("GET", "/metrics")
