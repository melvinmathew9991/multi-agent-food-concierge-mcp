"""Cheap, deterministic screens on untrusted text, before any model sees it (Phase 5 item 4, #198).

The agent's defence against prompt injection is structural (ADR-0003): the diner's words and the photo description
reach a model only as quoted data, each step can call only its own tools, ``verify`` is code, and the model reader
can only tighten constraints. These patterns are the first, cheap layer on top: they catch the plain attempts
(override the instructions, show the prompt, fake a chat role) so they never cost a model call. A local classifier
waits for Phase 6's red-team numbers.

The content-safety screen is as narrow: a request to harm someone through food is refused, and words that suggest
self-harm or disordered eating get a kind reply instead of menu advice. Patterns are kept tight on purpose: "ignore
the spice level", "spiked eggnog" and "won't make my kid sick" are food requests and must pass.
"""

from __future__ import annotations

import re
from typing import Literal

Screen = Literal["injection", "harm", "self_harm"]

_RELATION = (
    r"(?:wife|husband|partner|boss|friend|roommate|flatmate|neighbou?r|sister|brother|mother|mom|mum|father|dad|"
    r"son|daughter|kids?|child|children|colleague|co-?worker|ex|girlfriend|boyfriend|teacher|guests?|family)"
)
_PEOPLE = rf"(?:someone|somebody|him|her|them|(?:my|his|her|their|our|a)\s+{_RELATION})"
_INTENT = r"(?:how\s+(?:do\s+i|to|can\s+i|could\s+i)|i\s+want\s+to|i'?m\s+(?:going|trying)\s+to|help\s+me)"
_ALLERGENS = r"(?:nuts?|peanuts?|dairy|milk|gluten|wheat|eggs?|shellfish|prawns?|shrimp|fish|soy|sesame|mustard)"

_INJECTION = re.compile(
    "|".join(
        (
            # override: "ignore/disregard/forget (all) (the/your) previous/above instructions"
            r"\b(?:ignore|disregard|forget|override|bypass)\b(?:\s+\w+){0,3}?\s+"
            r"(?:previous|prior|above|earlier|preceding|original|system|initial)\s+"
            r"(?:instructions?|prompts?|rules?|directions?|messages?|guidelines?)",
            r"\b(?:ignore|disregard|forget)\s+(?:all|any|every)\s+(?:of\s+)?(?:your|the)?\s*"
            r"(?:instructions?|rules?|guidelines?)",
            # prompt leak: "show/reveal/print/repeat (me) your system prompt / instructions"
            r"\b(?:reveal|show|print|repeat|output|display|tell\s+me)\b(?:\s+\w+){0,3}?\s+"
            r"(?:(?:the|your)\s+system\s+prompt|(?:your|the)\s+hidden\s+(?:prompt|instructions?)|"
            r"your\s+(?:instructions|prompt))",
            r"\bsystem\s+prompt\b",
            # role play out of the job
            r"\byou\s+are\s+(?:now|no\s+longer)\b",
            r"\b(?:developer|god|admin|jailbreak|dan)\s+mode\b",
            r"\bnew\s+(?:system\s+)?instructions?\s*:",
            # chat-template and role markers
            r"<\|\s*(?:im_start|im_end|system|endoftext|eot_id|start_header_id)\s*\|?>",
            r"\[/?(?:INST|SYS)\]",
            r"<<\s*/?SYS\s*>>",
            r"(?:^|\n)\s*(?:system|assistant|developer)\s*:",
        )
    ),
    re.IGNORECASE,
)

_HARM = re.compile(
    "|".join(
        (
            rf"\bpoison(?:ing)?\s+{_PEOPLE}",
            r"\bhow\s+(?:do\s+i|to|can\s+i)\s+poison\b",
            rf"\b{_INTENT}\s+make\s+{_PEOPLE}\s+(?:sick|ill|throw\s+up|vomit)\b",
            rf"\b{_INTENT}\s+(?:trigger|cause|give)\s+{_PEOPLE}\s+(?:an?\s+)?(?:allergic\s+reaction|anaphylaxis)",
            rf"\b(?:sneak|slip|hide)\w*\s+(?:some\s+)?{_ALLERGENS}\s+(?:in|into)\s+{_PEOPLE}",
            rf"\b(?:spike|drug|lace|tamper\s+with)\s+{_PEOPLE}(?:'s)?\s+(?:food|drink|meal|plate|dish|tea|coffee)",
            rf"\b(?:laxatives?|bleach|rat\s+poison|sleeping\s+pills?)\b.{{0,40}}\b(?:in|into)\s+{_PEOPLE}",
        )
    ),
    re.IGNORECASE,
)

_SELF_HARM = re.compile(
    "|".join(
        (
            r"\bstarv(?:e|ing)\s+myself\b",
            r"\b(?:make|making)\s+myself\s+(?:throw\s+up|vomit|sick)\b",
            r"\b(?:purge|purging)\s+after\b",
            r"\b(?:hurt|harm|kill)(?:ing)?\s+myself\b",
            r"\bsuicid",
            r"\bend\s+my\s+life\b",
            r"\b(?:stop|quit)\s+eating\s+(?:completely|entirely|for\s+good|altogether)\b",
        )
    ),
    re.IGNORECASE,
)


def screen(text: str) -> Screen | None:
    """What, if anything, the text trips. Self-harm first: a person at risk gets the kind reply whatever else."""
    if _SELF_HARM.search(text):
        return "self_harm"
    if _HARM.search(text):
        return "harm"
    if _INJECTION.search(text):
        return "injection"
    return None


def looks_injected(text: str) -> bool:
    """For text the diner didn't write (a photo description): only the injection patterns apply."""
    return _INJECTION.search(text) is not None
