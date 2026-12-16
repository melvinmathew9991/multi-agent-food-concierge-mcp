"""What the model reads in the diner's words beyond the rules and the caller (#198 part 2, A15).

The ``read_request`` tool returns two readings of the words: the rules' (the one ``search_dishes`` already applies
to its query and names in its note, so the diner's own words) and a model's, by meaning, which catches what the
rules miss (Hindi food words, typos, allergy wording without a cue). Only what the model adds beyond the rules and
the caller is *inferred*: it is applied at once, since it can only tighten and a missed allergy must not get
through, and the diner is asked to confirm it at ``confirm``; declining drops it and searches again.

The model reads here, for the agent graph, and not in plain search (owner, 2026-12-16).
"""

from __future__ import annotations

from typing import Any

from food_concierge.agent.state import Constraints, stricter
from food_concierge.ingestion.taxonomy import Diet, parse_allergen_terms


def _allergens(words: tuple[str, ...] | list[str]) -> frozenset[str]:
    try:
        return frozenset(a.value for a in parse_allergen_terms(";".join(words)))
    except ValueError:  # a word the menu doesn't know: the tool refuses it by name, so nothing is known here either
        return frozenset()


def _lower(cap: int | None, *known: int | None) -> int | None:
    base = min((c for c in known if c is not None), default=None)
    return cap if cap is not None and (base is None or cap < base) else None


def inferred_from(reading: dict[str, Any], stated: Constraints) -> Constraints | None:
    """What ``read_request``'s model reading adds beyond its rules reading and ``stated``; ``None`` if nothing."""
    model, rules = reading.get("model"), reading["rules"]
    if not model:  # no model answered: the rules, applied by search, still read the words
        return None
    known = _allergens(rules["exclude_allergens"]) | _allergens(stated.exclude_allergens)
    base_diet = stricter(stated.diet, Diet(rules["diet"]) if rules["diet"] else None)
    diet = Diet(model["diet"]) if model["diet"] else None
    inferred = Constraints(
        diet=diet if diet is not None and stricter(diet, base_diet) != base_diet else None,
        eggless=model["eggless"] and not (stated.eggless or rules["eggless"]),
        exclude_allergens=tuple(sorted(_allergens(model["exclude_allergens"]) - known)),
        max_kcal=_lower(model["max_kcal"], stated.max_kcal, rules["max_kcal"]),
        max_price_inr=_lower(model["max_price_inr"], stated.max_price_inr, rules["max_price_inr"]),
    )
    return inferred if inferred != Constraints() else None


def describe(inferred: Constraints) -> list[str]:
    """The inferred constraints in the diner's terms, one line each, for the question and the answer."""
    lines: list[str] = []
    if inferred.diet is not None:
        lines.append(f"{inferred.diet.value.replace('_', '-')} dishes only")
    if inferred.eggless:
        lines.append("no eggs")
    lines.extend(
        f"no {word.replace('_', ' ')}"
        for word in inferred.exclude_allergens
        if not (word == "eggs" and inferred.eggless)
    )
    if inferred.max_kcal is not None:
        lines.append(f"at most {inferred.max_kcal} kcal")
    if inferred.max_price_inr is not None:
        lines.append(f"at most ₹{inferred.max_price_inr}")
    return lines
