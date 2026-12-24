"""Module 1, optional lab: time one request to a classifier and one to a text generator.

  uv run python m1/time_requests.py --new-tokens 8
  uv run python m1/time_requests.py --new-tokens 40

Prints, for each request, the time to first content and the total time, in
milliseconds. The classifier answers in one piece, so its two times are equal.
The generator streams, so they differ. Each request is repeated and the median
is shown. Times belong to this machine and this run.
"""

import argparse
import json
import statistics
import time

from inferlab import classifier, generator

TEXT = "Parcel left the depot two days ago and has not moved since"
PROMPT = "Write a short status update for a customer whose parcel is delayed."


def time_classifier(model, repeats: int) -> dict:
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        classifier.classify(model, TEXT)
        runs.append((time.perf_counter() - t0) * 1000)
    ms = statistics.median(runs)
    return {"request": "classifier", "new_tokens": 1, "first_content_ms": ms, "total_ms": ms}


def time_generator(tokenizer, model, new_tokens: int, repeats: int) -> dict:
    runs = [generator.run_request(tokenizer, model, PROMPT, new_tokens) for _ in range(repeats)]
    return {
        "request": "generator",
        "prompt_tokens": runs[0]["prompt_tokens"],
        "new_tokens": runs[0]["new_tokens"],
        "first_content_ms": statistics.median(r["first_content_s"] for r in runs) * 1000,
        "total_ms": statistics.median(r["total_s"] for r in runs) * 1000,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-tokens", type=int, default=16, help="how many tokens the generator writes (1 to 64)")
    ap.add_argument("--repeats", type=int, default=3, help="requests per row; the median is shown")
    ap.add_argument("--json", action="store_true", help="print the rows as JSON instead of a table")
    ap.add_argument("--check", action="store_true", help="also test what must hold in any run, whatever the machine")
    args = ap.parse_args()
    if not 1 <= args.new_tokens <= 64:
        ap.error("--new-tokens must be between 1 and 64 (long outputs are slow on a laptop CPU)")

    clf = classifier.build()
    tokenizer, model = generator.load()
    generator.run_request(tokenizer, model, PROMPT, 4)  # warm-up: the first call is slower than the rest
    classifier.classify(clf, TEXT)

    rows = [time_classifier(clf, args.repeats), time_generator(tokenizer, model, args.new_tokens, args.repeats)]
    if args.json:
        print(json.dumps(rows))
    else:
        print(f"{'request':<12}{'tokens out':>12}{'first content (ms)':>22}{'total (ms)':>14}")
        for r in rows:
            print(f"{r['request']:<12}{r['new_tokens']:>12}{r['first_content_ms']:>22.1f}{r['total_ms']:>14.1f}")
    if args.check:
        clf_row, gen_row = rows
        assert clf_row["first_content_ms"] == clf_row["total_ms"], "a classifier answers in one piece"
        assert 0 < gen_row["first_content_ms"] <= gen_row["total_ms"], "first content comes before the end"
        assert gen_row["new_tokens"] == args.new_tokens, "the output length is the one you asked for"
        print("timing checks ok: no timing threshold, only what must hold on any machine")


if __name__ == "__main__":
    main()
