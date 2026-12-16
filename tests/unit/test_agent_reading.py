"""What the model reads beyond the rules and the caller (#198 part 2, A15): only the difference is inferred."""

from __future__ import annotations

from typing import Any

import pytest

from food_concierge.agent.reading import describe, inferred_from
from food_concierge.agent.state import Constraints
from food_concierge.ingestion.taxonomy import Diet


def limits(**fields: Any) -> dict[str, Any]:
    """One reading, as ``read_request`` returns it."""
    base: dict[str, Any] = {
        "diet": None,
        "eggless": False,
        "exclude_allergens": [],
        "max_kcal": None,
        "max_price_inr": None,
    }
    return {**base, **fields}


def reading(model: dict[str, Any] | None, **rules: Any) -> dict[str, Any]:
    return {"rules": limits(**rules), "model": model, "not_recorded": []}


def test_an_allergen_only_the_model_reads_is_inferred() -> None:
    inferred = inferred_from(reading(limits(exclude_allergens=["milk"])), Constraints())

    assert inferred == Constraints(exclude_allergens=("milk",))


@pytest.mark.parametrize(
    ("answer", "stated", "rules"),
    [
        (None, Constraints(), {}),  # no model answered
        (limits(exclude_allergens=["milk"]), Constraints(exclude_allergens=("dairy",)), {}),  # the caller's word
        (limits(exclude_allergens=["peanuts"]), Constraints(), {"exclude_allergens": ["peanuts"]}),  # rules read it
        (limits(diet="vegetarian"), Constraints(diet=Diet.VEGAN), {}),  # looser than stated
        (limits(diet="vegan"), Constraints(), {"diet": "vegan"}),
        (limits(max_kcal=400), Constraints(max_kcal=300), {}),  # a higher cap than stated
        (limits(max_kcal=300), Constraints(), {"max_kcal": 300}),
        (
            limits(eggless=True, exclude_allergens=["eggs"]),
            Constraints(),
            {"eggless": True, "exclude_allergens": ["eggs"]},
        ),
        (limits(), Constraints(), {}),
    ],
)
def test_nothing_is_inferred_that_is_already_known_or_looser(
    answer: dict[str, Any] | None, stated: Constraints, rules: dict[str, Any]
) -> None:
    assert inferred_from(reading(answer, **rules), stated) is None


def test_only_tightenings_are_inferred() -> None:
    answer = limits(diet="vegan", eggless=True, exclude_allergens=["eggs", "sesame"], max_kcal=400, max_price_inr=250)
    stated = Constraints(diet=Diet.VEGETARIAN, exclude_allergens=("sesame",), max_kcal=500, max_price_inr=300)

    inferred = inferred_from(reading(answer), stated)

    assert inferred == Constraints(
        diet=Diet.VEGAN, eggless=True, exclude_allergens=("eggs",), max_kcal=400, max_price_inr=250
    )


def test_a_word_the_menu_does_not_know_leaves_the_model_reading_whole() -> None:
    inferred = inferred_from(
        reading(limits(exclude_allergens=["milk"])), Constraints(exclude_allergens=("unobtainium",))
    )

    assert inferred == Constraints(exclude_allergens=("milk",))


def test_inferred_constraints_read_in_the_diner_s_terms() -> None:
    every = Constraints(
        diet=Diet.VEGAN, eggless=True, exclude_allergens=("eggs", "tree_nuts"), max_kcal=400, max_price_inr=250
    )

    assert describe(every) == ["vegan dishes only", "no eggs", "no tree nuts", "at most 400 kcal", "at most ₹250"]
    assert describe(Constraints(exclude_allergens=("eggs",))) == ["no eggs"]
    assert describe(Constraints(diet=Diet.NON_VEGETARIAN)) == ["non-vegetarian dishes only"]


def test_tightening_never_loosens_either_side() -> None:
    mine = Constraints(diet=Diet.VEGETARIAN, exclude_allergens=("peanuts",), max_kcal=500)
    model = Constraints(diet=Diet.VEGAN, eggless=True, exclude_allergens=("milk", "peanuts"), max_price_inr=200)

    both = mine.tightened(model)

    assert both == Constraints(
        diet=Diet.VEGAN, eggless=True, exclude_allergens=("peanuts", "milk"), max_kcal=500, max_price_inr=200
    )
    assert mine.tightened(None) is mine
    assert Constraints(diet=Diet.VEGAN).tightened(Constraints(diet=Diet.VEGETARIAN)).diet == Diet.VEGAN
