
from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader


# Register API-key authentication as an OpenAPI security scheme.
# This enables the Authorize button in Swagger UI.
api_key_header = APIKeyHeader(
    name="x-api-key",
    scheme_name="APIKey",
    description="Enter your RF_API_KEY to authorize protected API endpoints.",
    auto_error=False,
)


def require_api_key(
    request: Request,
    x_api_key: str | None = Security(api_key_header),
) -> None:
    """Validate API key using constant-time comparison.

    Insecure development mode is permitted only when explicitly enabled.
    """

    expected: str | None = request.app.state.api_key

    # Allow unauthenticated requests only in explicitly enabled
    # insecure development mode when no API key is configured.
    if not expected and request.app.state.allow_insecure_dev:
        return

    # Reject requests if API authentication is not configured.
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured; set RF_API_KEY",
        )

    # Validate the supplied API key.
    if not x_api_key or not hmac.compare_digest(
        x_api_key.encode("utf-8"),
        expected.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
