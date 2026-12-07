import json

import botocore.exceptions as boto_errors
import httpx
import httpx2
import openai
import pytest
from pydantic import BaseModel, ValidationError

from food_concierge import errors
from food_concierge.models.provider_errors import FALLBACK_ERRORS, translate_provider_error

# openai>=3 is built on httpx2, so its exceptions carry httpx2 requests and responses.
_REQUEST = httpx2.Request("POST", "https://provider.test/v1/chat/completions")


def _status_error(cls: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    return cls("provider detail", response=httpx2.Response(status, request=_REQUEST), body=None)


def _bedrock_error(code: str) -> boto_errors.ClientError:
    return boto_errors.ClientError({"Error": {"Code": code, "Message": "provider detail"}}, "Converse")


def _validation_error() -> ValidationError:
    class Route(BaseModel):
        target: str

    try:
        Route.model_validate({})
    except ValidationError as exc:
        return exc
    raise AssertionError("validation should have failed")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_status_error(openai.AuthenticationError, 401), errors.ProviderAuthError),
        (_status_error(openai.PermissionDeniedError, 403), errors.ProviderAuthError),
        (_status_error(openai.RateLimitError, 429), errors.ProviderRateLimitedError),
        (_status_error(openai.NotFoundError, 404), errors.ProviderModelNotFoundError),
        (_status_error(openai.BadRequestError, 400), errors.ProviderRequestError),
        (_status_error(openai.UnprocessableEntityError, 422), errors.ProviderRequestError),
        (_status_error(openai.APIStatusError, 408), errors.ProviderTimeoutError),
        (_status_error(openai.InternalServerError, 500), errors.ProviderUnavailableError),
        (_status_error(openai.APIStatusError, 503), errors.ProviderUnavailableError),
        (_status_error(openai.ConflictError, 409), errors.ProviderUnavailableError),
        (openai.APITimeoutError(request=_REQUEST), errors.ProviderTimeoutError),
        (openai.APIConnectionError(request=_REQUEST), errors.ProviderUnavailableError),
        (httpx.ReadTimeout("slow"), errors.ProviderTimeoutError),
        (httpx.ConnectError("refused"), errors.ProviderUnavailableError),
        (httpx2.ReadTimeout("slow"), errors.ProviderTimeoutError),
        (httpx2.ConnectError("refused"), errors.ProviderUnavailableError),
        (TimeoutError(), errors.ProviderTimeoutError),
        (ConnectionRefusedError(), errors.ProviderUnavailableError),
        (json.JSONDecodeError("bad", "{", 0), errors.ProviderResponseError),
        (_validation_error(), errors.ProviderResponseError),
        (_bedrock_error("ThrottlingException"), errors.ProviderRateLimitedError),
        (_bedrock_error("AccessDeniedException"), errors.ProviderAuthError),
        (_bedrock_error("ValidationException"), errors.ProviderRequestError),
        (_bedrock_error("ModelTimeoutException"), errors.ProviderTimeoutError),
        (_bedrock_error("ResourceNotFoundException"), errors.ProviderModelNotFoundError),
        (_bedrock_error("ServiceUnavailableException"), errors.ProviderUnavailableError),
        (_bedrock_error("SomethingNew"), errors.ProviderUnavailableError),
        (boto_errors.ReadTimeoutError(endpoint_url="https://bedrock.test"), errors.ProviderTimeoutError),
        (boto_errors.EndpointConnectionError(endpoint_url="https://bedrock.test"), errors.ProviderUnavailableError),
        (boto_errors.NoCredentialsError(), errors.ProviderAuthError),
        (RuntimeError("unexpected"), errors.ProviderUnavailableError),
    ],
)
def test_provider_failures_map_to_app_errors(exc: BaseException, expected: type[errors.ProviderError]) -> None:
    err = translate_provider_error(exc, provider="groq")

    assert type(err) is expected
    assert isinstance(err, errors.ProviderError)
    assert err.provider == "groq"
    # Every translated failure either moves the chain on or is a request the next provider would reject too.
    assert isinstance(err, FALLBACK_ERRORS) != (expected is errors.ProviderRequestError)


def test_messages_never_carry_provider_detail() -> None:
    err = translate_provider_error(_status_error(openai.RateLimitError, 429), provider="groq")

    assert "provider detail" not in err.message
    assert err.message == errors.ProviderRateLimitedError.default_message


@pytest.mark.parametrize("wrapped", [True, False])
def test_output_the_provider_rejects_is_a_response_error_that_keeps_it(wrapped: bool) -> None:
    error = {
        "message": "Tool call validation failed: value must be one of 'peanuts', 'tree_nuts'",
        "code": "tool_use_failed",
        "failed_generation": '{"avoid_allergens": ["nuts"]}',
    }
    body = {"error": error} if wrapped else error
    exc = openai.BadRequestError("provider detail", response=httpx2.Response(400, request=_REQUEST), body=body)

    err = translate_provider_error(exc, provider="groq")

    assert type(err) is errors.ProviderResponseError
    assert isinstance(err, FALLBACK_ERRORS)
    assert (err.rejected_output, err.rejected_reason) == (error["failed_generation"], error["message"])
    assert err.message == errors.ProviderResponseError.default_message  # provider text stays off the message


def test_other_bad_requests_stay_request_errors() -> None:
    body = {"error": {"message": "context too long", "code": "context_length_exceeded"}}
    exc = openai.BadRequestError("provider detail", response=httpx2.Response(400, request=_REQUEST), body=body)

    assert type(translate_provider_error(exc, provider="groq")) is errors.ProviderRequestError
    bare = openai.BadRequestError("x", response=httpx2.Response(400, request=_REQUEST), body={"error": "text"})
    assert type(translate_provider_error(bare, provider="groq")) is errors.ProviderRequestError


def test_app_errors_pass_through_unchanged() -> None:
    original = errors.BudgetExceededError()

    assert translate_provider_error(original, provider="groq") is original


def test_only_request_and_deadline_errors_stop_the_fallback_chain() -> None:
    # A rejected request would be rejected by the next provider too, and with the deadline spent no provider
    # can start; every other failure may succeed elsewhere.
    stops = {cls for cls in _provider_error_classes() if not cls.falls_back}

    assert stops == {errors.ProviderRequestError, errors.DeadlineExceededError}


def test_the_fallback_chain_catches_exactly_the_errors_that_fall_back() -> None:
    # LangChain matches FALLBACK_ERRORS by isinstance, so a class that stops the chain must not inherit from one
    # that falls back.
    for cls in _provider_error_classes()[1:]:
        assert issubclass(cls, FALLBACK_ERRORS) == cls.falls_back, cls.__name__


def test_operator_problems_are_flagged() -> None:
    flagged = {cls for cls in _provider_error_classes() if cls.needs_attention}

    assert flagged == {errors.ProviderAuthError, errors.ProviderModelNotFoundError}


def _provider_error_classes() -> list[type[errors.ProviderError]]:
    found: list[type[errors.ProviderError]] = [errors.ProviderError]
    for cls in found:
        found.extend(cls.__subclasses__())
    return found
