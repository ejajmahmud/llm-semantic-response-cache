"""CLI entrypoint for llm-semantic-response-cache."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import CacheConfig, SemanticCacheError, SemanticResponseCache


def _run_demo() -> Dict[str, Any]:
    now = [100.0]
    cache = SemanticResponseCache(CacheConfig(ttl_seconds=120.0), clock=lambda: now[0])
    cache.put(
        prompt="Explain how to configure OTel traceparent headers in MCP requests",
        response="Pass traceparent inside params._meta following W3C 00-trace-span-flags format.",
        model="gpt-5-mini",
        temperature=0.0,
        tools=[{"name": "docs_search"}],
    )
    lookups = [
        cache.get(
            prompt="explain how to configure otel traceparent headers in mcp requests!",
            model="gpt-5-mini",
            temperature=0.0,
            tools=[{"name": "docs_search"}],
        ).to_dict(),
        cache.get(
            prompt="Explain how to configure OTel traceparent headers in MCP requests",
            model="gpt-5-mini",
            temperature=0.7,
            tools=[{"name": "docs_search"}],
        ).to_dict(),
    ]
    return {"lookups": lookups, "stats": cache.stats.to_dict()}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-semantic-response-cache",
        description="SimHash semantic cache with parameter-sensitive isolation and TTL eviction.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in semantic cache demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with config and ops list")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _run_demo()
        if args.json:
            print(json.dumps({"demo": True, **out}, indent=2))
        else:
            print(f"lookups={len(out['lookups'])} stats={out['stats']}")
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "ops" not in raw:
            raise SemanticCacheError("Input JSON must be an object containing an 'ops' list")
        now = [0.0]
        cfg = CacheConfig(**(raw.get("config") or {}))
        cache = SemanticResponseCache(cfg, clock=lambda: now[0])
        results: List[Dict[str, Any]] = []
        for op in raw["ops"]:
            if "now" in op:
                now[0] = float(op["now"])
            action = op.get("op")
            if action == "put":
                ent = cache.put(
                    prompt=op["prompt"],
                    response=op["response"],
                    model=op["model"],
                    temperature=op.get("temperature", 0.0),
                    system_prompt=op.get("system_prompt", ""),
                    tools=op.get("tools"),
                )
                results.append({"op": "put", "entry_id": ent.entry_id})
            elif action == "get":
                res = cache.get(
                    prompt=op["prompt"],
                    model=op["model"],
                    temperature=op.get("temperature", 0.0),
                    system_prompt=op.get("system_prompt", ""),
                    tools=op.get("tools"),
                )
                results.append({"op": "get", **res.to_dict()})
            else:
                raise SemanticCacheError(f"Unsupported cache op: {action!r}")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, SemanticCacheError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    payload = {"results": results, "stats": cache.stats.to_dict()}
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"ops={len(results)} stats={payload['stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
