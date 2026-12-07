"""How the query reader reads diners' phrasings (#142), from ``eval/datasets/query_constraints.yaml``.

Each phrasing lists what its words should add to a search: the allergens avoided, the diet, a price or calorie cap
(#172), and what is avoided or required that the menu doesn't record. Recall is over expected allergens (with the
implied ones, so "wheat" also expects gluten), like the tagger gate's; an over-read is anything read that wasn't
expected, a wish taken as avoidance, "not vegan" taken as vegan, or a cap no one stated. The set was drafted
alongside the reader, so it is in-sample; ``query_constraints_held_out.yaml`` (#180) was not, and splits into dev
and test by ``split_of``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from food_concierge.ingestion.taxonomy import Allergen, Diet, with_implied
from food_concierge.services.constraints import QueryReading, read_query


class Phrasing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    allergens: frozenset[Allergen] = frozenset()
    diet: Diet | None = None
    unsupported: tuple[str, ...] = ()
    max_price_inr: int | None = Field(default=None, gt=0)
    max_kcal: int | None = Field(default=None, gt=0)


class PhrasingSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = Field(ge=1)
    phrasings: tuple[Phrasing, ...]


@dataclass(frozen=True)
class PhrasingReport:
    phrasings: int
    expected_allergens: int
    read_allergens: int  # of the expected ones
    missed: tuple[str, ...]  # phrasings where something expected wasn't read
    over_read: tuple[str, ...]  # phrasings where something was read that wasn't expected

    @property
    def recall(self) -> float:
        return self.read_allergens / self.expected_allergens if self.expected_allergens else 1.0


Split = Literal["dev", "test"]


def load_phrasings(path: Path) -> PhrasingSet:
    return PhrasingSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def split_of(text: str) -> Split:
    """Dev or test, fixed by the text alone, so no one picks which phrasings land in test."""
    return "test" if hashlib.sha256(text.lower().encode("utf-8")).digest()[0] % 2 else "dev"


def in_split(phrasings: Sequence[Phrasing], split: Split) -> tuple[Phrasing, ...]:
    return tuple(p for p in phrasings if split_of(p.text) == split)


def score_phrasings(
    phrasings: Sequence[Phrasing], reader: Callable[[str], QueryReading] = read_query
) -> PhrasingReport:
    expected_total = read_total = 0
    missed: list[str] = []
    over: list[str] = []
    for phrasing in phrasings:
        reading = reader(phrasing.text)
        expected = with_implied(phrasing.allergens)
        read = reading.constraints.excluded
        expected_total += len(expected)
        read_total += len(expected & read)
        diet = reading.constraints.diet
        untracked = set(reading.untracked)
        caps = [
            (phrasing.max_price_inr, reading.constraints.max_price_inr),
            (phrasing.max_kcal, reading.constraints.max_kcal),
        ]
        if (
            expected - read
            or (phrasing.diet is not None and diet != phrasing.diet)
            or set(phrasing.unsupported) - untracked
            or any(want is not None and got != want for want, got in caps)
        ):
            missed.append(phrasing.text)
        if (
            read - expected
            or (diet is not None and diet != phrasing.diet)
            or untracked - set(phrasing.unsupported)
            or any(got is not None and got != want for want, got in caps)
        ):
            over.append(phrasing.text)
    return PhrasingReport(len(phrasings), expected_total, read_total, tuple(missed), tuple(over))


def render(report: PhrasingReport) -> str:
    lines = [
        f"{report.phrasings} phrasings; allergen recall {report.read_allergens}/{report.expected_allergens} "
        f"({report.recall:.3f}); {len(report.missed)} with something missed, {len(report.over_read)} over-read",
        *(f"missed: {text}" for text in report.missed),
        *(f"over-read: {text}" for text in report.over_read),
    ]
    return "\n".join(lines) + "\n"
