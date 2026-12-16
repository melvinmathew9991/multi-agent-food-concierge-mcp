"""The agent's only way to the domain: MCP tool calls, checked against each step's allow-list (architecture §6).

A call outside a step's list is refused before it is sent and logged as a security event. Every call but the
verifier's counts against the request's tool-call budget.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from food_concierge.errors import AgentBudgetError, ToolCallError, ToolNotAllowedError

logger = logging.getLogger(__name__)

READ_TOOLS = frozenset({"search_dishes", "find_similar", "get_dish", "check_allergens", "meal_totals"})

ALLOW_LISTS: Mapping[str, frozenset[str]] = {
    "load_context": frozenset({"read_request"}),  # the model's reading of the words (A15)
    "vision_agent": frozenset({"describe_image"}),  # the only step that may send a photo out
    "recommender": frozenset({"search_dishes", "find_similar", "get_dish"}),
    "meal_planner": frozenset({"search_dishes", "get_dish", "check_allergens", "meal_totals"}),
    "verify": frozenset({"get_dish", "check_allergens", "meal_totals"}),
    "single_agent": READ_TOOLS | {"describe_image"},
}
UNCOUNTED = frozenset({"verify"})  # the safety check is never cut short by a budget


class ToolSession(Protocol):
    """What the gateway needs of an MCP client session (``mcp.Client`` has it)."""

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any: ...


class ToolGateway:
    """MCP tool calls on behalf of a named step, inside its allow-list and the request's budget."""

    def __init__(self, session: ToolSession, max_tool_calls: int) -> None:
        self._session = session
        self._max_tool_calls = max_tool_calls

    async def call(self, step: str, tool: str, arguments: dict[str, Any], used: int) -> dict[str, Any]:
        """The tool's structured result. ``used`` is the request's count so far; the caller adds one when counted."""
        if tool not in ALLOW_LISTS.get(step, frozenset()):
            logger.warning(
                "tool outside allow-list refused", extra={"security_event": True, "step": step, "tool": tool}
            )
            raise ToolNotAllowedError()
        if step not in UNCOUNTED and used >= self._max_tool_calls:
            raise AgentBudgetError()
        result = await self._session.call_tool(tool, arguments)
        if result.is_error:
            text = result.content[0].text if result.content else ""
            raise ToolCallError(text or None)
        structured: dict[str, Any] = result.structured_content or {}
        return structured

    @staticmethod
    def counts(step: str) -> int:
        """How much one call by ``step`` adds to the budget."""
        return 0 if step in UNCOUNTED else 1
