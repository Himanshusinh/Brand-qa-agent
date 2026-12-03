"""Domain errors. Each one maps to a clear HTTP response in app/main.py.

Raising these (instead of letting raw library exceptions escape) means the API
always answers with the same JSON shape: {"error": <code>, "detail": <message>}.
"""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class UrlFetchError(AppError):
    """A document URL could not be fetched or had no readable text."""

    status_code = 422
    code = "url_unreachable"

    def __init__(self, url: str, reason: str):
        super().__init__(f"Could not fetch {url}: {reason}")
        self.url = url
        self.reason = reason


class NothingToIngestError(AppError):
    """Every document in an ingest request failed."""

    status_code = 422
    code = "nothing_ingested"

    def __init__(self, detail: str, failures: list[dict]):
        super().__init__(detail)
        self.failures = failures


class LLMTimeoutError(AppError):
    status_code = 504
    code = "llm_timeout"


class LLMNotConfiguredError(AppError):
    """No API key for the LLM provider yet: the app runs, but cannot embed or answer."""

    status_code = 503
    code = "llm_not_configured"


class LLMRateLimitError(AppError):
    """The provider said 429 / quota exceeded. `retry_after` is its suggested wait, if given."""

    status_code = 429
    code = "llm_rate_limited"

    def __init__(self, detail: str, retry_after: float | None = None):
        super().__init__(detail)
        self.retry_after = retry_after


class LLMProviderError(AppError):
    status_code = 502
    code = "llm_provider_error"


class VectorStoreError(AppError):
    status_code = 503
    code = "vector_store_unavailable"
