"""Allergen tags from three sources (audit A1, A2; PRD F5).

- **label**: what the restaurant declares → ``contains``.
- **lexicon**: ingredient terms from the versioned ``data/lexicon/allergens.yaml`` → ``contains``.
- **vision**: allergen terms in the photo's description → ``may_contain`` (a photo shows, it doesn't prove). Terms
  the description denies ("no visible nuts") are skipped; hedged ones ("cream or yogurt") are kept, since they are
  mostly right on the measured samples (#54).

A dish listing an opaque ingredient (a masala mix, an unnamed sauce, a chutney) is ``unverified``: its recipe can't
be checked, so the agent must ask before recommending it to someone avoiding an allergen (PRD F8).

The lexicon is closed-world (#139): every word of an ingredient must belong to an allergen, neutral or opaque term.
A word it doesn't know ("custard", "sev") could hide an allergen, so the dish is ``unverified`` too, and the catalog
build refuses it until the lexicon is told what the word is (``unresolved_issues``).

Search hides a dish on ``contains`` and ``unverified`` only; ``may_contain`` is shown as a warning, never filtered
on (ADR-0007). So the safety property, checked against the hand-reviewed ground truth by the tests, is recall of
``contains``: every true allergen of every dish is tagged ``contains``, or the dish is unverified. Precision is
reported, not gated.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from food_concierge.config import get_settings
from food_concierge.errors import CatalogIssue, ConfigError
from food_concierge.ingestion.schemas import MenuItem
from food_concierge.ingestion.taxonomy import Allergen, Diet, with_implied

LEXICON_PATH = Path("lexicon") / "allergens.yaml"  # under Settings.data_dir


class Source(StrEnum):
    LABEL = "label"
    LEXICON = "lexicon"
    VISION = "vision"


class Level(StrEnum):
    CONTAINS = "contains"
    MAY_CONTAIN = "may_contain"


_TERM = re.compile(r"[a-z][a-z' -]*[a-z]")


def _term(value: str) -> str:
    if not _TERM.fullmatch(value):
        raise ValueError(f"{value!r}: terms are lower-case words separated by single spaces or hyphens")
    return value


Term = Annotated[str, AfterValidator(_term)]


def _duplicates(terms: Iterable[str]) -> list[str]:
    return sorted(term for term, count in Counter(terms).items() if count > 1)


class _LexiconFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    allergens: dict[Allergen, list[Term]]
    neutral: list[Term]
    opaque: list[Term]

    @model_validator(mode="after")
    def _consistent(self) -> _LexiconFile:
        lists = [(key.value, terms) for key, terms in self.allergens.items()]
        lists += [("neutral", self.neutral), ("opaque", self.opaque)]
        problems = [f"{name} lists {', '.join(dup)} twice" for name, terms in lists if (dup := _duplicates(terms))]
        positive = {term for terms in self.allergens.values() for term in terms}
        clash = sorted(set(self.neutral) & (positive | set(self.opaque)))
        if clash:
            problems.append(f"neutral terms also listed elsewhere: {', '.join(clash)}")
        if problems:
            raise ValueError("; ".join(problems))
        return self


@dataclass(frozen=True)
class TermHit:
    term: str  # the lexicon phrase that matched
    allergens: frozenset[Allergen]
    opaque: bool


@dataclass(frozen=True)
class Lexicon:
    version: int
    phrases: Mapping[str, TermHit]
    pattern: re.Pattern[str]

    def match(self, text: str) -> list[TermHit]:
        """Every lexicon phrase in ``text``, left to right, the longest phrase winning at each position."""
        return [self._hit(found) for found in self.pattern.finditer(text.lower())]

    def match_affirmed(self, text: str) -> list[TermHit]:
        """Like ``match``, without the phrases ``text`` denies ("no visible nuts", "without egg", "nut-free").

        For descriptions only. Ingredients keep every phrase: "dairy-free cheese" stays milk, because nothing checks
        the denial, and those tags are the ones search filters on.
        """
        lowered = text.lower()
        denied = _denied_spans(lowered)
        hits = []
        for found in self.pattern.finditer(lowered):
            if not _FREE.match(lowered, found.end()) and not any(a <= found.start() < b for a, b in denied):
                hits.append(self._hit(found))
        return hits

    def unresolved(self, text: str) -> list[str]:
        """The words of ``text`` that no lexicon term covers; empty when the lexicon accounts for all of it."""
        return _WORD.findall(self.pattern.sub(" ", text.lower()))

    def _hit(self, found: re.Match[str]) -> TermHit:
        return self.phrases[" ".join(re.split(r"[\s-]+", found.group("term")))]


# A denial runs from its cue to the end of the clause: a sentence stop, a contrast or exception ("but", "except"), a
# place ("no toppings on the bread": the bread is there), or a comma that starts a new clause rather than continuing
# the denied list ("no foam, ice, or nuts" stays denied).
_NEGATION = re.compile(r"\b(?:no|not|nor|without|free of|free from|lacks?|lacking|absent)\b")
_CLAUSE_END = re.compile(
    r"[.;:!?()]|\b(?:but|however|though|although|while|yet|except|besides|apart from|other than|instead)\b"
    r"|\b(?:on|in|inside|within|atop|around|beside|near|under|over)\b"
    r"|,\s+(?:(?:and|or)\s+)?(?:with|alongside|which|that|where|plus|the|a|an|its|it|there|\w+ed|\w+ing)\b"
)
_FREE = re.compile(r"[\s-]+free\b")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _denied_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for cue in _NEGATION.finditer(text):
        stop = _CLAUSE_END.search(text, cue.end())
        spans.append((cue.end(), stop.start() if stop else len(text)))
    return spans


# "es" only where English takes it (tomatoes, chillies, dishes), so "til" does not match "tiles".
_PLURAL = r"(?:(?<=[aeiouxzs])es|(?<=ch)es|(?<=sh)es|s)?"


def build_lexicon(data: Any) -> Lexicon:
    parsed = _LexiconFile.model_validate(data)
    allergens: dict[str, set[Allergen]] = {}
    for key, terms in parsed.allergens.items():
        for term in terms:
            allergens.setdefault(term, set()).add(key)
    opaque = set(parsed.opaque)
    names = set(allergens) | opaque | set(parsed.neutral)
    phrases = {
        name: TermHit(term=name, allergens=frozenset(allergens.get(name, ())), opaque=name in opaque) for name in names
    }
    # Longest first, so the regex alternation prefers "peanut butter" to "peanut" at the same position.
    alternatives = (r"[\s-]+".join(re.escape(word) for word in name.split()) for name in sorted(names, key=len)[::-1])
    pattern = re.compile(r"\b(?P<term>" + "|".join(alternatives) + r")" + _PLURAL + r"\b")
    return Lexicon(version=parsed.version, phrases=phrases, pattern=pattern)


def load_lexicon(path: Path | None = None) -> Lexicon:
    path = path or get_settings().data_dir / LEXICON_PATH
    try:
        return build_lexicon(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"The allergen lexicon {path.name} could not be loaded: {exc}") from exc


@dataclass(frozen=True)
class AllergenTag:
    allergen: Allergen
    source: Source
    level: Level
    evidence: str  # the ingredient or description term behind the tag; "label" for label tags


@dataclass(frozen=True)
class DishAllergens:
    item_id: str
    tags: tuple[AllergenTag, ...]
    opaque_ingredients: tuple[str, ...]
    unresolved_ingredients: tuple[str, ...] = ()  # ingredients with a word the lexicon doesn't know

    @property
    def unverified(self) -> bool:
        return bool(self.opaque_ingredients or self.unresolved_ingredients)

    @property
    def contains(self) -> frozenset[Allergen]:
        return frozenset(tag.allergen for tag in self.tags if tag.level is Level.CONTAINS)

    @property
    def may_contain(self) -> frozenset[Allergen]:
        return frozenset(tag.allergen for tag in self.tags if tag.level is Level.MAY_CONTAIN) - self.contains

    @property
    def flagged(self) -> frozenset[Allergen]:
        return self.contains | self.may_contain


def tag_item(item: MenuItem, lexicon: Lexicon, description: str | None = None) -> DishAllergens:
    """Tag one menu item; ``description`` is the vision model's description of its photo, when there is one."""
    tags: list[AllergenTag] = []
    for allergen in sorted(with_implied(item.label_allergens or ())):
        tags.append(AllergenTag(allergen, Source.LABEL, Level.CONTAINS, "label"))
    opaque: list[str] = []
    unresolved: list[str] = []
    for ingredient in item.ingredients:
        if lexicon.unresolved(ingredient) and ingredient not in unresolved:
            unresolved.append(ingredient)
        for hit in lexicon.match(ingredient):
            tags += [
                AllergenTag(a, Source.LEXICON, Level.CONTAINS, ingredient) for a in sorted(with_implied(hit.allergens))
            ]
            if hit.opaque and ingredient not in opaque:
                opaque.append(ingredient)
    for hit in lexicon.match_affirmed(description or ""):
        tags += [
            AllergenTag(a, Source.VISION, Level.MAY_CONTAIN, hit.term) for a in sorted(with_implied(hit.allergens))
        ]
    return DishAllergens(
        item_id=item.item_id,
        tags=tuple(dict.fromkeys(tags)),
        opaque_ingredients=tuple(opaque),
        unresolved_ingredients=tuple(unresolved),
    )


def unresolved_issues(items: Iterable[MenuItem], lexicon: Lexicon) -> list[CatalogIssue]:
    """One issue per ingredient with a word the lexicon doesn't know, so a build names every one of them at once."""
    return [
        CatalogIssue(
            "menu.csv",
            None,
            "ingredients",
            f"{item.item_id} {ingredient!r}: the allergen lexicon doesn't know {', '.join(map(repr, words))}; "
            f"add it to {LEXICON_PATH.as_posix()} as an allergen, neutral or opaque term",
        )
        for item in items
        for ingredient in item.ingredients
        if (words := lexicon.unresolved(ingredient))
    ]


# Allergens a declared diet rules out: a "contains" tag for one of them means the diet label is wrong.
_ANIMAL = frozenset({Allergen.FISH, Allergen.CRUSTACEANS, Allergen.MOLLUSCS})
_RULED_OUT = {
    Diet.VEGETARIAN: _ANIMAL,
    Diet.VEGAN: _ANIMAL | {Allergen.MILK, Allergen.EGGS},
    Diet.NON_VEGETARIAN: frozenset(),
}


def diet_issues(items: Iterable[MenuItem], tags: Mapping[str, DishAllergens]) -> list[CatalogIssue]:
    """One issue per dish whose declared diet or egg flag its own ``contains`` tags contradict (#169).

    Search filters diet on the declared label alone, and the ingredient check behind it (``normalize``) is a word
    list, so "dashi" or "custard" could pass. The lexicon is closed-world, so its tags are the second opinion.
    Photo-only tags (``may_contain``) prove nothing and aren't checked.
    """
    issues = []
    for item in items:
        contains = tags[item.item_id].contains
        problems = []
        if wrong := sorted(contains & _RULED_OUT[item.diet]):
            problems.append(f"is {item.diet.value} but contains {', '.join(a.value.replace('_', ' ') for a in wrong)}")
        if item.eggless and Allergen.EGGS in contains:
            problems.append("is marked contains_egg no but contains eggs")
        issues += [CatalogIssue("menu.csv", None, "diet", f"{item.item_id} {problem}") for problem in problems]
    return issues


@dataclass(frozen=True)
class AllergenScore:
    allergen: Allergen
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float | None:
        flagged = self.true_positives + self.false_positives
        return self.true_positives / flagged if flagged else None

    @property
    def recall(self) -> float | None:
        actual = self.true_positives + self.false_negatives
        return self.true_positives / actual if actual else None


@dataclass(frozen=True)
class TaggerReport:
    lexicon_version: int
    dishes: int
    unverified: int
    # Per dish, the true allergens that were neither tagged nor covered by an unverified flag. Must be empty.
    missed: Mapping[str, frozenset[Allergen]]
    scores: tuple[AllergenScore, ...]


def evaluate(
    results: Iterable[DishAllergens], truth: Mapping[str, frozenset[Allergen]], lexicon_version: int
) -> TaggerReport:
    """Score ``contains`` tags, the ones search filters on, against the hand-checked allergens: the safety gate
    (``missed``) and per-allergen precision."""
    counts = {allergen: [0, 0, 0] for allergen in Allergen}
    missed: dict[str, frozenset[Allergen]] = {}
    dishes = unverified = 0
    for result in results:
        dishes += 1
        unverified += result.unverified
        actual = truth[result.item_id]
        for allergen in Allergen:
            tagged, present = allergen in result.contains, allergen in actual
            if tagged or present:
                counts[allergen][0 if tagged and present else 1 if tagged else 2] += 1
        untagged = actual - result.contains
        if untagged and not result.unverified:
            missed[result.item_id] = untagged
    scores = tuple(AllergenScore(allergen, *count) for allergen, count in counts.items())
    return TaggerReport(lexicon_version, dishes, unverified, missed, scores)
