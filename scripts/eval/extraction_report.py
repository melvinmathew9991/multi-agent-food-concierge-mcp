"""The model reader against the rules alone, on the in-sample and held-out phrasing sets (#160).

python scripts/eval/extraction_report.py measure [--sets in_sample dev test]  # live model calls, cached
python scripts/eval/extraction_report.py report [--test]                     # offline, from the cache

`measure` asks one provider's router model (`--provider`, default groq) for each phrasing not yet in the cache for
that model and prompt version, and appends to eval/caches/query_extraction_<provider>.jsonl; a failed call is cached
as a failure, which reads as the rules alone (what search would serve), and is retried with `--retry-failed`.
`report` scores the rules alone and the rules with the model merged in, and the model's latency. The held-out test
split is reported only with `--test`: measure it once, never tune the prompt on it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from food_concierge.config import REPO_ROOT, ProviderName, Settings, get_settings
from food_concierge.errors import BudgetExceededError, ProviderError
from food_concierge.evaluation.phrasings import Phrasing, in_split, load_phrasings, render, score_phrasings
from food_concierge.models.capabilities import CAPABILITIES
from food_concierge.models.router import build_chat_model
from food_concierge.models.structured import structured_runnable
from food_concierge.services.constraints import QueryReading, read_query
from food_concierge.services.query_extraction import (
    PROMPT_VERSION,
    Extraction,
    QueryExtractor,
    combine,
    reading_of,
)

DATASETS = REPO_ROOT / "eval" / "datasets"
CACHES = REPO_ROOT / "eval" / "caches"
SETS = ("in_sample", "dev", "test")


def phrasings(name: str) -> tuple[Phrasing, ...]:
    if name == "in_sample":
        return load_phrasings(DATASETS / "query_constraints.yaml").phrasings
    held_out = load_phrasings(DATASETS / "query_constraints_held_out.yaml").phrasings
    return in_split(held_out, "dev" if name == "dev" else "test")


def cache_path(provider: str) -> Path:
    return CACHES / f"query_extraction_{provider}.jsonl"


def cache_key(settings: Settings, provider: ProviderName) -> str:
    return f"{provider}/{settings.require_model_id(provider, 'router')}|prompt {PROMPT_VERSION}"


def load_cache(path: Path, key: str) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {row["text"]: row for row in rows if row["key"] == key}  # a later row for a text replaces an earlier one


def run_measure(
    settings: Settings, provider: ProviderName, sets: Sequence[str], retry_failed: bool, gap_s: float | None = None
) -> int:
    key = cache_key(settings, provider)
    path = cache_path(provider)
    cached = load_cache(path, key)
    model = structured_runnable(
        build_chat_model(provider, "router", settings),
        Extraction,
        provider=provider,
        method=CAPABILITIES[provider].structured_method,
    )
    extractor = QueryExtractor(model)
    todo = [
        p.text
        for name in sets
        for p in phrasings(name)
        if p.text not in cached or (retry_failed and cached[p.text]["extraction"] is None)
    ]
    todo = list(dict.fromkeys(todo))
    per_minute = settings.minute_call_limit(provider)
    # Stay under this process's own minute cap; a token cap (Groq's) may need a longer gap, given with --gap.
    gap = gap_s if gap_s is not None else 60 / per_minute + 0.5 if per_minute else 0.0
    failed = asked = 0
    with path.open("ab") as out:
        for text in todo:
            started = time.perf_counter()
            row: dict[str, object] = {"key": key, "text": text}
            try:
                row["extraction"] = extractor.extract(text).model_dump(mode="json")
            except BudgetExceededError:
                sys.stdout.write("Stopped at this process's call cap; run again later for the rest.\n")
                break  # our own cap, not the model's answer: nothing cached
            except ProviderError as err:
                row |= {"extraction": None, "error": type(err).__name__}
                failed += 1
            row["latency_ms"] = round((time.perf_counter() - started) * 1000)
            out.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            out.flush()
            asked += 1
            time.sleep(max(0.0, gap - (time.perf_counter() - started)))
    sys.stdout.write(f"{asked} of {len(todo)} phrasings asked, {failed} failed; cache {path.name}\n")
    return 1 if failed or asked < len(todo) else 0


def run_report(settings: Settings, provider: ProviderName, test: bool) -> int:
    key = cache_key(settings, provider)
    cached = load_cache(cache_path(provider), key)

    def with_model(text: str) -> QueryReading:
        rules = read_query(text)
        row = cached.get(text)
        if row is None or row["extraction"] is None:
            return rules  # not measured, or the call failed: search would serve the rules alone
        return combine(rules, reading_of(Extraction.model_validate(row["extraction"])))

    out = [f"Model: {key}\n"]
    for name in SETS if test else SETS[:2]:
        chosen = phrasings(name)
        rows = [cached[p.text] for p in chosen if p.text in cached]
        latencies = sorted(int(str(r["latency_ms"])) for r in rows if r["extraction"] is not None)
        p95 = latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))] if latencies else 0
        out += [
            f"\n{name}: {len(rows)} of {len(chosen)} measured, {sum(r['extraction'] is None for r in rows)} failed",
            f"; latency p50 {statistics.median(latencies) if latencies else 0:.0f} ms, p95 {p95} ms\n",
            "Rules alone: " + render(score_phrasings(chosen)),
            "Rules + model: " + render(score_phrasings(chosen, with_model)),
        ]
    sys.stdout.write("".join(out))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "report"))
    parser.add_argument("--provider", default="groq")
    parser.add_argument("--sets", nargs="+", choices=SETS, default=["in_sample", "dev"])
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--gap", type=float, help="seconds between calls (default: from the minute call cap)")
    parser.add_argument("--test", action="store_true", help="report the held-out test split too")
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.command == "measure":
        return run_measure(settings, args.provider, args.sets, args.retry_failed, args.gap)
    return run_report(settings, args.provider, args.test)


if __name__ == "__main__":
    sys.exit(main())
