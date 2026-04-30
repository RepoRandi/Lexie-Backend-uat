"""
User-friendly error messages for API and streaming responses.
Maps technical exceptions to clear, actionable messages so users
see helpful text instead of raw errors or generic "something went wrong".
"""


def _is_timeout_error(error: Exception) -> bool:
    """Return True if the exception represents a timeout."""
    err_str = (str(error) or "").lower()
    err_type = type(error).__name__.lower()
    if "timeout" in err_type or "timeout" in err_str:
        return True
    if "timed out" in err_str or "deadline" in err_str:
        return True
    # asyncio.TimeoutError, concurrent.futures.TimeoutError
    if "timeouterror" in err_type:
        return True
    return False


def _is_rate_limit_error(error: Exception) -> bool:
    """Return True if the exception indicates rate limiting (429)."""
    err_str = (str(error) or "").lower()
    return "429" in err_str or "rate limit" in err_str or "too many requests" in err_str


def _is_quota_error(error: Exception) -> bool:
    """Return True if the exception indicates quota exceeded."""
    err_str = (str(error) or "").lower()
    return "quota" in err_str or "resource exhausted" in err_str


def _is_empty_response_error(error: Exception) -> bool:
    """Return True if the exception is about empty AI response."""
    err_str = (str(error) or "").lower()
    return "empty response" in err_str or "no response" in err_str


def get_user_friendly_stream_error(error: Exception) -> dict:
    """
    Map an exception to a user-friendly message for streaming error chunks.
    Returns a dict with "content" (and optionally "code") for use in
    type="error" payloads. Message text is chosen so the frontend can
    match "timeout" / "rate limit" etc. and show the right ERROR_MESSAGES.
    """
    content: str
    code: str = "generic"
    if _is_timeout_error(error):
        content = (
            "The request took too long to complete. "
            "The service may be busy. Please try again in a few moments. "
            "If this keeps happening, open Help & Support from the menu to report the issue."
        )
        code = "timeout"
    elif _is_rate_limit_error(error):
        content = (
            "Too many requests. Please wait a moment and try again. "
            "If this keeps happening, open Help & Support from the menu to report the issue."
        )
        code = "rate_limit"
    elif _is_quota_error(error):
        content = (
            "The service has reached its limit for now. Please try again later. "
            "If this keeps happening, open Help & Support from the menu to report the issue."
        )
        code = "quota"
    elif _is_empty_response_error(error):
        content = (
            "The AI didn't return a response. Please try again. "
            "If it keeps happening, open Help & Support from the menu to report the issue."
        )
        code = "empty"
    else:
        content = (
            "Something went wrong while processing your request. Please try again. "
            "If this keeps happening, open Help & Support from the menu to report the issue."
        )
    return {"content": content, "code": code}


def get_http_error_for_exception(error: Exception) -> tuple[int, str]:
    """
    Map an exception to (status_code, detail) for HTTPException.
    Returns user-friendly detail strings, not raw exception messages.
    """
    if _is_timeout_error(error):
        return (
            504,
            "The request took too long. The service may be busy. Please try again in a few moments.",
        )
    if _is_rate_limit_error(error):
        return (
            429,
            "Too many requests. Please wait a moment and try again.",
        )
    if _is_quota_error(error):
        return (
            429,
            "The service has reached its limit for now. Please try again later.",
        )
    # Default: 500 with a generic message (do not expose str(e) to client)
    return (
        500,
        "Something went wrong while processing your request. Please try again. "
        "If this keeps happening, open Help & Support to report the issue.",
    )
