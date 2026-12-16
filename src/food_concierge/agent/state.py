"""What the graph carries between steps: the request, the supervisor's route, a proposal and the verifier's verdict.

Everything here is data: the agent's own structured outputs (``Route``) are validated pydantic models, and the
diner's words travel as plain strings that every prompt quotes as data, never as instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from food_concierge.ingestion.taxonomy import Diet

Step = Literal["vision_agent", "recommender", "meal_planner", "respond"]
# Why a request ended before a verified answer: each gets a safe, fixed reply.
Stop = Literal[
    "empty",
    "too_long",
    "injection",  # the screens in ``guards``
    "harm",
    "self_harm",
    "hops",
    "repairs",
    "tool_calls",
    "tool_error",
    "nothing_found",
]


_STRICTNESS = (Diet.VEGAN, Diet.VEGETARIAN, Diet.NON_VEGETARIAN)


def stricter(a: Diet | None, b: Diet | None) -> Diet | None:
    """The stricter of two diets; no diet is the loosest."""
    diets = [d for d in (a, b) if d is not None]
    return min(diets, key=_STRICTNESS.index) if diets else None


def _lowest(*caps: int | None) -> int | None:
    return min((c for c in caps if c is not None), default=None)


@dataclass(frozen=True)
class Budgets:
    """Per request (architecture §6). The verifier's own tool calls don't count: a budget never skips the check."""

    tool_calls: int = 8
    hops: int = 4  # supervisor decisions
    repairs: int = 2  # proposals sent back by the verifier


class Route(BaseModel):
    """The supervisor's choice of the next step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    next: Step
    reason: str = Field(default="", max_length=200)


class Constraints(BaseModel):
    """The diner's limits, in the search tools' own argument names: the arguments are the contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    diet: Diet | None = None
    eggless: bool = False
    exclude_allergens: tuple[str, ...] = ()
    max_kcal: int | None = Field(default=None, gt=0)
    max_price_inr: int | None = Field(default=None, gt=0)

    def tightened(self, other: Constraints | None) -> Constraints:
        """Both sets at once: the stricter diet, every allergen, the lower cap. Never looser than either."""
        if other is None:
            return self
        return Constraints(
            diet=stricter(self.diet, other.diet),
            eggless=self.eggless or other.eggless,
            exclude_allergens=tuple(dict.fromkeys((*self.exclude_allergens, *other.exclude_allergens))),
            max_kcal=_lowest(self.max_kcal, other.max_kcal),
            max_price_inr=_lowest(self.max_price_inr, other.max_price_inr),
        )

    def tool_args(self) -> dict[str, Any]:
        """Only the constraints that are set, as ``search_dishes`` takes them."""
        args = self.model_dump(mode="json", exclude_defaults=True)
        if "exclude_allergens" in args:
            args["exclude_allergens"] = list(args["exclude_allergens"])
        return args


class Proposal(BaseModel):
    """A specialist's answer, before the verifier has checked it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["dishes", "meal"]
    dish_ids: tuple[str, ...]
    diners: int = 1
    note: str | None = None  # the search tool's note: constraints read from the words, what the menu doesn't record


class Verdict(BaseModel):
    """The verifier's finding on a proposal: ``violations`` send it back, ``to_confirm`` asks the diner first."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    violations: tuple[str, ...] = ()  # dish ids that break a constraint
    to_confirm: tuple[str, ...] = ()  # what the diner should approve: unverified recipes, photo-only allergens
    facts: tuple[str, ...] = ()  # verified lines the answer is written from


class AgentState(TypedDict, total=False):
    request: str
    image_base64: str | None
    constraints: Constraints  # what the caller set: the diner's own limits
    inferred: Constraints | None  # what the model read beyond them; applied, and confirmed at ``confirm`` (A15)
    inferred_ok: bool  # the diner has confirmed ``inferred``
    diners: int  # how many share a planned meal; 1 when not given
    description: str | None  # the vision agent's words for the photo
    route: Route | None
    proposal: Proposal | None
    verdict: Verdict | None
    exclude_ids: list[str]  # dishes the verifier rejected, kept out of later proposals
    hops: int
    repairs: int
    tool_calls: int
    stopped: Stop | None
    answer: str
