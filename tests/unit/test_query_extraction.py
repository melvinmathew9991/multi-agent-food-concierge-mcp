"""The model reader (#160): its answer becomes a QueryReading, merges with the rules' only to tighten, and falls
back to the rules alone when the model can't answer. The measurement script reads its cache offline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from food_concierge.config import REPO_ROOT, Settings
from food_concierge.errors import BudgetExceededError, ProviderResponseError
from food_concierge.ingestion.taxonomy import Allergen, Diet
from food_concierge.services.constraints import UNTRACKED_NAMES, read_query
from food_concierge.services.query_extraction import (
    MAX_QUERY_CHARS,
    MODEL_UNTRACKED,
    RULES_ONLY_UNTRACKED,
    SYSTEM_PROMPT,
    Extraction,
    QueryExtractor,
    combine,
    messages_for,
    reading_of,
)

A = Allergen


def extractor(answer: Extraction | Exception, seen: list[Any] | None = None) -> QueryExtractor:
    def reply(messages: Any) -> Extraction:
        if seen is not None:
            seen.append(messages)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return QueryExtractor(RunnableLambda(reply))


def test_the_model_names_what_the_menu_does_not_record_as_the_reader_does() -> None:
    assert set(MODEL_UNTRACKED) | set(RULES_ONLY_UNTRACKED) == set(UNTRACKED_NAMES)
    assert not set(MODEL_UNTRACKED) & set(RULES_ONLY_UNTRACKED)
    assert all(allergen.value in SYSTEM_PROMPT for allergen in Allergen)


def test_a_rules_only_name_survives_the_merge() -> None:
    rules = read_query("something for a sore throat")

    assert combine(rules, reading_of(Extraction())).untracked == ("medical suitability",)


def test_an_extraction_reads_as_the_readers_type() -> None:
    reading = reading_of(
        Extraction(
            avoid_allergens=[A.WHEAT, A.EGGS],
            diet="vegan",
            max_price_inr=200,
            max_kcal=500,
            menu_does_not_record=["sugar", "sugar"],
        ),
        include_unverified=True,
    )

    c = reading.constraints
    assert c.exclude_allergens == {A.WHEAT, A.GLUTEN, A.EGGS}
    assert (c.eggless, c.diet, c.max_price_inr, c.max_kcal, c.include_unverified) == (True, Diet.VEGAN, 200, 500, True)
    assert reading.untracked == ("sugar",)
    assert reading_of(Extraction()).constraints.diet is None


def test_combining_only_tightens() -> None:
    rules = read_query("no peanuts under 300 rupees, nothing too spicy")
    model = reading_of(Extraction(avoid_allergens=[A.MILK], diet="vegetarian", max_price_inr=500))

    both = combine(rules, model)

    assert both.constraints.exclude_allergens == {A.PEANUTS, A.MILK}
    assert (both.constraints.diet, both.constraints.max_price_inr) == (Diet.VEGETARIAN, 300)
    assert both.untracked == ("spice level",)
    assert combine(rules, reading_of(Extraction())).constraints == rules.constraints


def test_what_the_model_reads_is_no_longer_unread() -> None:
    rules = read_query("nuts? no way, not for me")
    assert rules.unread  # the rules see nuts near a negation without reading them as avoided

    both = combine(rules, reading_of(Extraction(avoid_allergens=[A.PEANUTS, A.TREE_NUTS])))

    assert both.unread == frozenset()
    assert both.constraints.exclude_allergens >= rules.unread


def test_read_merges_the_models_answer_and_wraps_the_request_as_data() -> None:
    seen: list[Any] = []
    reading = extractor(Extraction(avoid_allergens=[A.MILK]), seen).read("no doodh " + "x" * 2000)

    assert A.MILK in reading.constraints.exclude_allergens
    (system, human) = seen[0]
    assert system == ("system", SYSTEM_PROMPT)
    assert human[1].startswith("<request>\nno doodh ")
    assert human[1].endswith("\n</request>")
    assert len(human[1]) == len("<request>\n\n</request>") + MAX_QUERY_CHARS
    assert messages_for("hi")[1] == ("human", "<request>\nhi\n</request>")


@pytest.mark.parametrize("error", [ProviderResponseError("bad", provider="groq"), BudgetExceededError("cap")])
def test_read_falls_back_to_the_rules_when_the_model_cannot_answer(error: Exception) -> None:
    text = "no peanuts, a sweet"

    assert extractor(error).read(text, include_unverified=True) == read_query(text, include_unverified=True)


def test_other_errors_are_not_swallowed() -> None:
    with pytest.raises(ValueError, match="bug"):
        extractor(ValueError("bug")).read("anything")


# The measurement script, offline: its cache, its report, its stop at our own call cap.


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "extraction_report", REPO_ROOT / "scripts" / "eval" / "extraction_report.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = load_script()
    monkeypatch.setattr(module, "CACHES", tmp_path)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    return module


def settings() -> Settings:
    return Settings(_env_file=None, gemini_api_key=SecretStr("k" * 40))


def test_measure_caches_answers_and_failures_and_stops_at_our_own_cap(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    texts = [p.text for p in script.phrasings("dev")][:4]
    answers: list[Extraction | Exception] = [
        Extraction(avoid_allergens=[A.MILK]),
        ProviderResponseError("bad", provider="gemini"),
        BudgetExceededError("cap"),
    ]
    monkeypatch.setattr(script, "build_chat_model", lambda *a, **k: None)
    monkeypatch.setattr(script, "structured_runnable", lambda *a, **k: None)
    monkeypatch.setattr(script.QueryExtractor, "extract", lambda self, text: _next(answers))

    code = script.run_measure(settings(), "gemini", ["dev"], retry_failed=False)

    rows = [json.loads(line) for line in script.cache_path("gemini").read_text(encoding="utf-8").splitlines()]
    assert code == 1
    assert [r["text"] for r in rows] == texts[:2]
    assert rows[0]["extraction"]["avoid_allergens"] == ["milk"]
    assert (rows[1]["extraction"], rows[1]["error"]) == (None, "ProviderResponseError")
    assert "Stopped at this process's call cap" in capsys.readouterr().out
    cached = script.load_cache(script.cache_path("gemini"), script.cache_key(settings(), "gemini"))
    assert set(cached) == set(texts[:2])
    assert script.load_cache(script.cache_path("gemini"), "another model") == {}


def _next(answers: list[Extraction | Exception]) -> Extraction:
    answer = answers.pop(0)
    if isinstance(answer, Exception):
        raise answer
    return answer


def test_report_scores_rules_alone_and_with_the_model(script: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    dev = script.phrasings("dev")
    key = script.cache_key(settings(), "gemini")
    rows = [
        {"key": key, "text": dev[0].text, "extraction": Extraction().model_dump(mode="json"), "latency_ms": 900},
        {"key": key, "text": dev[1].text, "extraction": None, "error": "ProviderTimeoutError", "latency_ms": 8000},
    ]
    script.cache_path("gemini").write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))

    assert script.run_report(settings(), "gemini", test=False) == 0
    out = capsys.readouterr().out
    assert f"dev: 2 of {len(dev)} measured, 1 failed; latency p50 900 ms, p95 900 ms" in out
    assert "Rules alone: " in out
    assert "Rules + model: " in out
    assert "\ntest:" not in out

    script.run_report(settings(), "gemini", test=True)
    assert "\ntest: 0 of" in capsys.readouterr().out


def test_main_dispatches(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(script, "get_settings", settings)
    monkeypatch.setattr(script, "run_measure", lambda *a: calls.append("measure"))
    monkeypatch.setattr(script, "run_report", lambda *a: calls.append("report"))

    assert script.main(["measure"]) is None
    assert script.main(["report", "--test"]) is None
    assert calls == ["measure", "report"]
