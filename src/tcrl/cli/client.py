"""Client utilities for tcrl CLI - handles SDK client creation and configuration.

This module provides functions for creating and configuring the Tcrl SDK
client, with proper error handling for common issues like authentication
and network errors.
"""

import sys
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

from .exceptions import TcrlCliError

if TYPE_CHECKING:
    from tcrl.lib.public_interfaces.rest_client import RestClient


def create_rest_client() -> "RestClient":
    """Create and configure a RestClient instance with proper error handling.

    This function handles the creation of the ServiceClient and RestClient,
    with appropriate error messages for common failure cases.

    Returns:
        A configured RestClient instance

    Raises:
        TcrlCliError: If client creation fails
    """
    # Lazy import to avoid slow startup
    from tcrl import ServiceClient

    try:
        service_client = ServiceClient()
        return service_client.create_rest_client()
    except ImportError as e:
        raise TcrlCliError(
            f"Failed to import Tcrl SDK: {e}",
            "Please ensure the tcrl package is properly installed.",
        )
    except ValueError as e:
        # Often indicates missing or invalid API key
        raise TcrlCliError(f"Configuration error: {e}", "Please check your Tcrl API credentials.")
    except Exception as e:
        # Catch-all for other errors
        raise TcrlCliError(
            f"Failed to connect to Tcrl API: {e}",
            "Please check your network connection and API configuration.",
        )


# Type variable for decorator
F = TypeVar("F", bound=Callable[..., Any])  # pylint: disable=invalid-name

# (exception type, CLI title, base detail text)
_ErrorHandler = tuple[type[BaseException], str, "str | None"]


def _api_error_handlers() -> tuple[_ErrorHandler, ...]:
    """Build the exception -> CLI message mapping.

    The SDK import is lazy so that short-lived CLI invocations do not pay the
    import cost. Order matters: subclasses must come before their bases.
    """
    from tcrl._exceptions import (
        APIConnectionError,
        APIError,
        APIStatusError,
        APITimeoutError,
        AuthenticationError,
        BadRequestError,
        InternalServerError,
        NotFoundError,
        PermissionDeniedError,
        RateLimitError,
        UnprocessableEntityError,
    )

    return (
        (NotFoundError, "Resource not found", None),
        (
            AuthenticationError,
            "Authentication failed",
            "Please check your API key or authentication credentials.",
        ),
        (
            PermissionDeniedError,
            "Permission denied",
            "You don't have permission to access this resource.",
        ),
        (BadRequestError, "Invalid request", None),
        (UnprocessableEntityError, "Invalid data provided", None),
        (RateLimitError, "Rate limit exceeded", "Please wait a moment before trying again."),
        (
            InternalServerError,
            "Internal server error",
            "The Tcrl API encountered an internal error. Please try again later.",
        ),
        (
            APITimeoutError,
            "Request timeout",
            "The request to Tcrl API timed out. Please try again.",
        ),
        (
            APIConnectionError,
            "Connection failed",
            "Could not connect to the Tcrl API. Please check your network connection.",
        ),
        (APIStatusError, "API error (status {status})", None),
        (APIError, "API error occurred", None),
    )


def _format_details(exc: BaseException, base_details: "str | None") -> "str | None":
    message = getattr(exc, "message", None)
    if base_details is None:
        return f"Details: {message}" if message else None
    if message:
        return f"{base_details}\nDetails: {message}"
    return base_details


def _to_cli_error(exc: BaseException, handlers: tuple[_ErrorHandler, ...]) -> TcrlCliError:
    """Translate an SDK exception into a user-facing CLI error."""
    for exc_type, title, base_details in handlers:
        if isinstance(exc, exc_type):
            status = getattr(exc, "status_code", "unknown")
            return TcrlCliError(title.format(status=status), _format_details(exc, base_details))

    return TcrlCliError(f"Unexpected error occurred: {exc}", None)


def _unexpected_error(exc: Exception) -> TcrlCliError:
    details = None
    if sys.stderr.isatty():
        # Only include the traceback when stderr is a terminal (for debugging).
        import io
        import traceback

        buffer = io.StringIO()
        traceback.print_exc(file=buffer)
        details = buffer.getvalue()
    return TcrlCliError(f"Unexpected error occurred: {exc}", details)


def handle_api_errors(func: F) -> F:
    """Decorator for handling common API errors.

    This decorator catches common exceptions from the Tcrl API
    and provides user-friendly error messages.

    Args:
        func: Function to wrap with error handling

    Returns:
        Wrapped function with error handling
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # Lazy import to avoid slow startup
        handlers = _api_error_handlers()

        try:
            return func(*args, **kwargs)
        except (TcrlCliError, KeyboardInterrupt):
            # Re-raise our own errors and interrupts without modification.
            raise
        except tuple(handler[0] for handler in handlers) as e:
            raise _to_cli_error(e, handlers)
        except Exception as e:  # pylint: disable=broad-except,broad-exception-caught
            raise _unexpected_error(e)

    return cast(F, wrapper)
