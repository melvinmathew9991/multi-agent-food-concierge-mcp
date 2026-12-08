"""Application error hierarchy.

Every error carries a stable ``code`` and the HTTP status the API maps it to, so
the API layer can translate errors generically instead of per-type branching.
Messages on these errors are safe to show to users; provider details belong in
the chained ``__cause__`` and the logs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CatalogIssue:
    """One problem found in a catalog file; ``line`` and ``column`` are None when they don't apply."""

    file: str
    line: int | None
    column: str | None
    message: str

    def __str__(self) -> str:
        where = self.file if self.line is None else f"{self.file}:{self.line}"
        return f"{where} {self.column}: {self.message}" if self.column else f"{where}: {self.message}"


class AppError(Exception):
    code: str = "internal_error"
    http_status: int = 500
    default_message: str = "Something went wrong on our side."

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.default_message)

    @property
    def message(self) -> str:
        return str(self)


class ConfigError(AppError):
    code = "config_error"
    default_message = "The service is misconfigured."


class InputValidationError(AppError):
    code = "invalid_input"
    http_status = 422
    default_message = "The request is invalid."


class NotFoundError(AppError):
    code = "not_found"
    http_status = 404
    default_message = "No dish has that id."


class NotReadyError(AppError):
    code = "not_ready"
    http_status = 503
    default_message = "The search index is not ready yet."


class RetrievalError(AppError):
    code = "retrieval_error"
    default_message = "Search failed."


class CatalogValidationError(AppError):
    # Raised by ingestion after every row has been checked, so one run reports every problem in the files.
    code = "catalog_invalid"
    default_message = "The catalog files are invalid."

    def __init__(self, issues: Sequence[CatalogIssue]) -> None:
        super().__init__(f"The catalog files have {len(issues)} problem(s).")
        self.issues = tuple(issues)


class EvaluationError(AppError):
    # An evaluation input is missing, stale or used out of turn (a cache miss, an unlocked or premature test split).
    code = "evaluation_error"
    default_message = "The evaluation inputs are not usable."


class ToolNotAllowedError(AppError):
    # An agent asked for a tool outside its allow-list (architecture §6, least privilege): a security event.
    code = "tool_not_allowed"
    http_status = 403
    default_message = "That step may not use that tool."


class AgentBudgetError(AppError):
    # A request spent its tool-call budget; the graph answers safely instead of going on.
    code = "agent_budget"
    http_status = 429
    default_message = "The request needed more steps than allowed."


class ToolCallError(AppError):
    # A tool answered with an error; its text is the server's message, written to be safe to show.
    code = "tool_error"
    http_status = 502
    default_message = "A tool call failed."


class PhotoSourceError(AppError):
    # Fetching catalog photos from Wikimedia Commons failed, or a file no longer matches its pinned hash.
    code = "photo_source_error"
    http_status = 502
    default_message = "The photo source returned an error."


class ProviderError(AppError):
    code = "provider_error"
    http_status = 502
    default_message = "The model service returned an error."
    # falls_back: another provider may succeed where this one failed.
    # needs_attention: an operator must fix something (credentials, a retired model), so it is logged at ERROR.
    falls_back: bool = True
    needs_attention: bool = False

    def __init__(self, message: str | None = None, *, provider: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider


class ProviderAuthError(ProviderError):
    code = "provider_auth_error"
    default_message = "The model service rejected our credentials."
    needs_attention = True


class ProviderRequestError(ProviderError):
    # The request itself was rejected (bad parameters, context too long); the next provider would reject it too.
    code = "provider_bad_request"
    default_message = "The model service could not handle this request."
    falls_back = False


class ProviderRateLimitedError(ProviderError):
    code = "provider_rate_limited"
    http_status = 429
    default_message = "The model service is busy. Please retry shortly."


class BudgetExceededError(ProviderError):
    # Our own cap on a provider (models/usage.py), reached before its quota is: another provider's quota is separate.
    code = "budget_exceeded"
    http_status = 429
    default_message = "Today's usage limit for this model has been reached."


class ProviderTimeoutError(ProviderError):
    code = "provider_timeout"
    http_status = 504
    default_message = "The model service took too long to respond."


class DeadlineExceededError(ProviderError):
    # Not a ProviderTimeoutError: the fallback chain matches by type, and with the deadline spent
    # no later provider can start either.
    code = "deadline_exceeded"
    http_status = 504
    default_message = "The request took too long."
    falls_back = False


class ProviderUnavailableError(ProviderError):
    code = "provider_unavailable"
    http_status = 503
    default_message = "The model service is unavailable."


class ProviderModelNotFoundError(ProviderUnavailableError):
    # Free-tier models are retired or closed to new accounts without notice; the configured name needs updating.
    code = "provider_model_unavailable"
    default_message = "The configured model is not available."
    needs_attention = True


class ProviderResponseError(ProviderError):
    code = "provider_bad_response"
    default_message = "The model returned an unusable response."

    def __init__(
        self,
        message: str | None = None,
        *,
        provider: str | None = None,
        rejected_output: str | None = None,
        rejected_reason: str | None = None,
    ) -> None:
        super().__init__(message, provider=provider)
        # When the provider itself rejected the model's output (Groq's tool_use_failed, #186): that output and why,
        # for the structured-output repair turn. Provider text, so never shown to users.
        self.rejected_output = rejected_output
        self.rejected_reason = rejected_reason
