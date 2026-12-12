#!/usr/bin/env python3
"""Manual capacity check using real text and a fresh long-test server."""
import argparse
import json
import urllib.request
from pathlib import Path


def post(route, payload):
    request = urllib.request.Request(
        "http://127.0.0.1:8080/" + route, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=86400) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--tokens", type=int, choices=(131072, 262144, 524288), required=True)
    parser.add_argument("--question", required=True, help="Ask about a fact in the retained prefix")
    args = parser.parse_args()
    with args.corpus.open(encoding="utf-8") as source:
        text = source.read(4 * args.tokens)
    prefix = post("tokenize", {"content": text, "add_special": True})["tokens"]
    suffix = post("tokenize", {"content": "\n\n" + args.question, "add_special": False})["tokens"]
    if len(prefix) < args.tokens or not 0 < len(suffix) < args.tokens:
        raise SystemExit("Supply a longer real corpus and a short question. No padding is allowed.")
    tokens = prefix[:args.tokens - len(suffix)] + suffix
    result = post("completion", {"prompt": tokens, "n_predict": 128, "temperature": 0,
                                 "cache_prompt": False, "stream": False})
    timings = result["timings"]
    if result.get("truncated", True) or timings["prompt_n"] != args.tokens or timings.get("cache_n", 0):
        raise SystemExit(f"Did not independently evaluate the requested prefix. {timings}")
    print(json.dumps({"timings": timings, "answer": result["content"]}, indent=2))


if __name__ == "__main__":
    main()
