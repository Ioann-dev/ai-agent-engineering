"""Sanitized error responses. Nothing from an exception body ever reaches a client.

Unexpected exceptions are contained by ``RequestContextMiddleware`` (see middleware.py), which
sits outside the router and answers with a fixed 500 body.
"""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ai_agent_engineering.api.models import ErrorBody, ErrorResponse


class ApiError(Exception):
    """An error the API chooses to report: fixed status, code and message."""

    def __init__(
        self, status: int, code: str, message: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}


def _request_id(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def error_response(
    request: Request,
    status: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, request_id=_request_id(request))
    )
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


_HTTP_CODES = {
    400: ("bad_request", "The request could not be parsed."),
    415: ("unsupported_media_type", "The content type is not supported."),
    404: ("not_found", "The resource was not found."),
    405: ("method_not_allowed", "The method is not allowed for this resource."),
}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(request, exc.status, exc.code, exc.message, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Locations and error types only: FastAPI's default echoes the rejected input.
        problems = [
            ".".join(str(part) for part in err["loc"])[:80] + f" ({err['type']})"
            for err in exc.errors()[:10]
        ]
        message = "The request is invalid: " + "; ".join(problems)
        return error_response(request, 422, "validation_error", message)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code, message = _HTTP_CODES.get(exc.status_code, ("http_error", "The request failed."))
        return error_response(request, exc.status_code, code, message)
