"""Allergen lexicon, three-source tagging, scoring, and the safety gate on the authored catalog."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from food_concierge.config import REPO_ROOT
from food_concierge.errors import ConfigError
from food_concierge.ingestion.allergens import (
    AllergenTag,
    DishAllergens,
    Level,
    Lexicon,
    Source,
    build_lexicon,
    diet_issues,
    evaluate,
    load_lexicon,
    tag_item,
    unresolved_issues,
)
from food_concierge.ingestion.loader import load_catalog
from food_concierge.ingestion.schemas import MenuItem
from food_concierge.ingestion.taxonomy import Allergen

A = Allergen
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "catalog"


@pytest.fixture(scope="module")
def report_script() -> ModuleType:
    path = REPO_ROOT / "scripts" / "eval" / "allergen_report.py"
    spec = importlib.util.spec_from_file_location("allergen_report", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["allergen_report"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def lexicon() -> Lexicon:
    return load_lexicon(REPO_ROOT / "data" / "lexicon" / "allergens.yaml")


def allergens_in(lexicon: Lexicon, text: str) -> set[Allergen]:
    return {allergen for hit in lexicon.match(text) for allergen in hit.allergens}


def item(**changes: Any) -> MenuItem:
    base: dict[str, Any] = {
        "item_id": "t1",
        "restaurant_id": "r1",
        "name": "Test Dish",
        "description": "A dish used only in tests.",
        "category": "main",
        "cuisine": "north_indian",
        "ingredients": ("rice",),
        "diet": "non_vegetarian",
        "contains_egg": False,
        "serves": (1, 1),
        "price_inr": 100,
        "kcal": 100,
        "protein_g": 5,
        "carbs_g": 15,
        "fat_g": 2,
        "rating": 4.0,
        "review_count": 1,
        "label_allergens": None,
    }
    return MenuItem.model_validate(base | changes)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("peanut butter", {A.PEANUTS}),  # the longest phrase wins: not milk
        ("almond butter", {A.TREE_NUTS}),
        ("coconut milk", set()),
        ("makki atta", set()),
        ("rice noodles", set()),
        ("glutinous rice", set()),
        ("eggplant", set()),
        ("eggless sponge", set()),
        ("prawns", {A.CRUSTACEANS}),  # plurals
        ("fishes", {A.FISH}),
        ("a wall of small tiles", set()),  # "es" only after a vowel or s, x, z, ch, sh: not "til" + "es"
        ("Cashews", {A.TREE_NUTS}),  # case
        ("soy-sauce", {A.SOY, A.WHEAT}),  # hyphenated phrase
        ("egg noodles", {A.EGGS, A.WHEAT}),
        ("hing", {A.WHEAT}),
        ("kimchi", {A.FISH, A.CRUSTACEANS}),
        ("dairy-free cheese", {A.MILK}),  # negations are ignored on purpose
        ("sesame burger bun", {A.SESAME, A.WHEAT}),
    ],
)
def test_lexicon_matching(lexicon: Lexicon, text: str, expected: set[Allergen]) -> None:
    assert allergens_in(lexicon, text) == expected


@pytest.mark.parametrize(
    ("text", "opaque"),
    [("chaat masala", True), ("garam masala", False), ("chilli sauce", True), ("soy sauce", False), ("farsan", True)],
)
def test_opaque_terms(lexicon: Lexicon, text: str, opaque: bool) -> None:
    assert any(hit.opaque for hit in lexicon.match(text)) is opaque


@pytest.mark.parametrize(
    ("text", "unknown"),
    [
        ("Paneer Butter", []),
        ("basil walnut pesto", []),  # once only "pesto" was unknown, and its parmesan went untagged
        ("dried red chillies", []),  # plurals
        ("almond custard", []),
        ("nut oil", ["nut"]),  # "nuts" is a term, "nut" isn't: unknown, not clean
        ("eggless sponge", ["eggless", "sponge"]),
        ("chef's special", ["chef's", "special"]),
    ],
)
def test_unresolved_words(lexicon: Lexicon, text: str, unknown: list[str]) -> None:
    assert lexicon.unresolved(text) == unknown


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("pesto", {A.MILK, A.TREE_NUTS}),
        ("custard", {A.EGGS, A.MILK}),
        ("aioli", {A.EGGS}),
        ("couscous", {A.WHEAT}),
        ("beer batter", {A.WHEAT}),
        ("surimi", {A.FISH}),
        ("dashi", {A.FISH}),
        ("kalamari", {A.MOLLUSCS}),
        ("nutella", {A.MILK, A.SOY, A.TREE_NUTS}),
        ("rai", {A.MUSTARD}),
        ("sarson ka saag", {A.MUSTARD}),
        ("pearl spot", {A.FISH}),
    ],
)
def test_terms_added_with_the_closed_world(lexicon: Lexicon, text: str, expected: set[Allergen]) -> None:
    assert allergens_in(lexicon, text) == expected


def test_an_unknown_ingredient_makes_the_dish_unverified(lexicon: Lexicon) -> None:
    dish = item(ingredients=("rice", "wobbly jelly", "paneer", "wobbly jelly"))

    result = tag_item(dish, lexicon)

    assert result.contains == {A.MILK}
    assert result.opaque_ingredients == ()
    assert result.unresolved_ingredients == ("wobbly jelly",)
    assert result.unverified
    [issue] = unresolved_issues([item(ingredients=("rice", "wobbly jelly"))], lexicon)
    assert str(issue) == (
        "menu.csv ingredients: t1 'wobbly jelly': the allergen lexicon doesn't know 'wobbly', 'jelly'; "
        "add it to lexicon/allergens.yaml as an allergen, neutral or opaque term"
    )


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"diet": "vegetarian", "label_allergens": "fish"}, "t1 is vegetarian but contains fish"),
        ({"diet": "vegetarian", "ingredients": ("rice", "prawn")}, None),  # the word list stops it first
        (
            {"diet": "vegan", "label_allergens": "milk; shellfish"},
            "t1 is vegan but contains crustaceans, milk, molluscs",
        ),
        ({"diet": "vegan", "label_allergens": "eggs"}, "t1 is vegan but contains eggs"),
        ({"diet": "vegetarian", "label_allergens": "eggs"}, "t1 is marked contains_egg no but contains eggs"),
    ],
)
def test_tags_that_contradict_the_diet_are_issues(
    lexicon: Lexicon, changes: dict[str, Any], problem: str | None
) -> None:
    # Search trusts the declared diet, so the closed-world tags check it (#169).
    if problem is None:
        with pytest.raises(ValueError, match="lists meat or fish"):
            item(**changes)
        return
    dish = item(**changes)
    issues = diet_issues([dish], {dish.item_id: tag_item(dish, lexicon)})
    assert problem in [issue.message for issue in issues]
    assert all(str(issue).startswith("menu.csv diet: ") for issue in issues)


def test_consistent_diets_and_photo_only_tags_are_not_issues(lexicon: Lexicon) -> None:
    dishes = [
        item(diet="non_vegetarian", contains_egg=True, label_allergens="fish; milk; eggs"),
        item(item_id="t2", diet="vegetarian", contains_egg=True, ingredients=("paneer", "egg")),
        item(item_id="t3", diet="vegan", ingredients=("rice", "coconut milk")),
    ]
    tags = {dish.item_id: tag_item(dish, lexicon) for dish in dishes}
    # A photo shows, it doesn't prove: "may_contain" never contradicts a label.
    photo = item(item_id="t4", diet="vegan")
    tags["t4"] = tag_item(photo, lexicon, "Rice topped with prawns and a fried egg.")
    assert tags["t4"].may_contain
    assert diet_issues([*dishes, photo], tags) == []


@pytest.mark.parametrize("raw_dir", [REPO_ROOT / "data" / "raw", FIXTURE], ids=["catalog", "fixture"])
def test_every_catalog_ingredient_is_resolved(lexicon: Lexicon, raw_dir: Path) -> None:
    assert unresolved_issues(load_catalog(raw_dir).catalog.items, lexicon) == []


@pytest.mark.parametrize("raw_dir", [REPO_ROOT / "data" / "raw", FIXTURE], ids=["catalog", "fixture"])
def test_every_catalog_diet_matches_its_tags(lexicon: Lexicon, raw_dir: Path) -> None:
    items = load_catalog(raw_dir).catalog.items
    assert diet_issues(items, {dish.item_id: tag_item(dish, lexicon) for dish in items}) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A creamy drink with no visible foam, ice, or solid ingredients like fruit or nuts.", set()),
        ("Served without egg or cream.", set()),
        ("A nut-free cake.", set()),
        ("Not fried; dusted with flour.", {A.WHEAT}),  # the denial ends at the clause
        ("No nuts, but topped with sesame seeds.", {A.SESAME}),
        ("Served without rice, topped with cashews.", {A.TREE_NUTS}),  # a comma that starts a new clause
        ("There are no garnishes other than almonds.", {A.TREE_NUTS}),  # an exception is affirmed
        ("No other toppings are visible on the bread.", {A.WHEAT}),  # a place is affirmed
        ("Fried spices or nuts.", {A.PEANUTS, A.TREE_NUTS}),  # hedged alternatives are kept
        ("Peanuts, no egg.", {A.PEANUTS}),  # a denial reaches forward only
    ],
)
def test_descriptions_skip_denied_terms(lexicon: Lexicon, text: str, expected: set[Allergen]) -> None:
    assert {allergen for hit in lexicon.match_affirmed(text) for allergen in hit.allergens} == expected


def test_ingredients_keep_denied_terms(lexicon: Lexicon) -> None:
    dish = item(ingredients=("dairy-free cheese",))

    result = tag_item(dish, lexicon, description="A slice with no visible nuts.")

    assert result.contains == {A.MILK}
    assert result.may_contain == frozenset()


def test_three_sources_and_levels(lexicon: Lexicon) -> None:
    dish = item(ingredients=("paneer", "chaat masala", "atta"), label_allergens=frozenset({A.MILK}), diet="vegetarian")

    result = tag_item(dish, lexicon, description="Paneer cubes with a sprinkle of sesame and crushed peanuts")

    assert AllergenTag(A.MILK, Source.LABEL, Level.CONTAINS, "label") in result.tags
    assert AllergenTag(A.MILK, Source.LEXICON, Level.CONTAINS, "paneer") in result.tags
    assert AllergenTag(A.GLUTEN, Source.LEXICON, Level.CONTAINS, "atta") in result.tags  # wheat implies gluten
    assert AllergenTag(A.SESAME, Source.VISION, Level.MAY_CONTAIN, "sesame") in result.tags
    assert result.contains == {A.MILK, A.WHEAT, A.GLUTEN}
    assert result.may_contain == {A.SESAME, A.PEANUTS}  # milk is seen too, but already "contains"
    assert result.flagged == {A.MILK, A.WHEAT, A.GLUTEN, A.SESAME, A.PEANUTS}
    assert result.unverified
    assert result.opaque_ingredients == ("chaat masala",)


def test_label_keys_get_their_implied_keys(lexicon: Lexicon) -> None:
    result = tag_item(item(label_allergens=frozenset({A.WHEAT})), lexicon)

    assert result.contains == {A.WHEAT, A.GLUTEN}
    assert not result.unverified


def test_evaluate_counts_and_gate() -> None:
    results = [
        DishAllergens("d1", (AllergenTag(A.MILK, Source.LEXICON, Level.CONTAINS, "ghee"),), ()),
        DishAllergens("d2", (AllergenTag(A.SOY, Source.LABEL, Level.CONTAINS, "label"),), ()),
        DishAllergens("d3", (), ("chutney",)),
    ]
    truth = {"d1": frozenset({A.MILK, A.MUSTARD}), "d2": frozenset(), "d3": frozenset({A.PEANUTS})}

    report = evaluate(results, truth, lexicon_version=7)
    scores = {score.allergen: score for score in report.scores}

    assert (report.lexicon_version, report.dishes, report.unverified) == (7, 3, 1)
    assert report.missed == {"d1": {A.MUSTARD}}  # d3 is unverified, so its untagged peanuts pass the gate
    assert (scores[A.MILK].precision, scores[A.MILK].recall) == (1.0, 1.0)
    assert (scores[A.SOY].precision, scores[A.SOY].recall) == (0.0, None)
    assert (scores[A.MUSTARD].precision, scores[A.MUSTARD].recall) == (None, 0.0)
    assert scores[A.LUPIN].precision is None


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"version": 1, "allergens": {"milk": ["ghee", "ghee"]}, "neutral": [], "opaque": []}, "milk lists ghee twice"),
        ({"version": 1, "allergens": {"milk": ["Ghee"]}, "neutral": [], "opaque": []}, "lower-case words"),
        ({"version": 1, "allergens": {"milk": ["ghee"]}, "neutral": ["ghee"], "opaque": []}, "neutral terms also"),
        ({"version": 1, "allergens": {"dairy": ["ghee"]}, "neutral": [], "opaque": []}, "Input should be"),
        ({"version": 0, "allergens": {}, "neutral": [], "opaque": []}, "greater than or equal to 1"),
    ],
)
def test_invalid_lexicon_is_refused(tmp_path: Path, data: dict[str, Any], message: str) -> None:
    path = tmp_path / "allergens.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_lexicon(path)


def test_missing_or_malformed_lexicon_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="could not be loaded"):
        load_lexicon(tmp_path / "missing.yaml")
    (tmp_path / "bad.yaml").write_text("version: [1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not be loaded"):
        load_lexicon(tmp_path / "bad.yaml")


def test_default_lexicon_path_comes_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "lexicon").mkdir()
    (tmp_path / "lexicon" / "allergens.yaml").write_text(
        "version: 3\nallergens: {milk: [ghee]}\nneutral: []\nopaque: []\n", encoding="utf-8"
    )
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    assert load_lexicon().version == 3
    assert build_lexicon({"version": 2, "allergens": {}, "neutral": [], "opaque": ["sauce"]}).version == 2


@pytest.mark.parametrize("raw_dir", [REPO_ROOT / "data" / "raw", FIXTURE], ids=["catalog", "fixture"])
def test_safety_gate(lexicon: Lexicon, raw_dir: Path) -> None:
    # Every hand-checked allergen of every dish is tagged, or the dish is unverified (Phase 2 DoD).
    loaded = load_catalog(raw_dir)

    report = evaluate((tag_item(i, lexicon) for i in loaded.catalog.items), loaded.true_allergens, lexicon.version)

    assert report.missed == {}
    # "Unverified" asks the user to confirm; it must stay the exception, not a way around the gate.
    assert report.unverified / report.dishes <= 0.25


def test_report_script(report_script: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    assert report_script.main() == 0
    out = capsys.readouterr().out
    assert "Safety gate: PASS" in out
    assert "| milk |" in out


def test_report_lists_misses(report_script: ModuleType) -> None:
    report = evaluate([DishAllergens("d1", (), ())], {"d1": frozenset({A.FISH})}, lexicon_version=1)

    text = report_script.render(report)

    assert "Safety gate: FAIL" in text
    assert "missed d1: fish" in text
