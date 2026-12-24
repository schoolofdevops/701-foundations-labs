"""Readiness check: run the classifier once and the text generator once.

Run it from the labs folder:  uv run python -m inferlab.ready
It prints one line per step and ends with a READY line when both ran. The first
run downloads the small model (about 1 GiB); later runs find it in the cache.
"""

import platform
import sys
import time

import psutil
import torch
import transformers

from inferlab import classifier, generator
from inferlab.models import MODEL_ID, MODEL_REVISION

GiB = 1024**3
failures: list[str] = []


def ok(msg: str) -> None:
    print(f"[ok]   {msg}", flush=True)


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"[FAIL] {msg}", flush=True)


def check_machine() -> None:
    system, machine = platform.system(), platform.machine()
    supported = (system == "Darwin" and machine == "arm64") or (
        system == "Linux" and machine in ("x86_64", "AMD64")
    )
    detail = f"{system} {machine}, Python {platform.python_version()}, torch {torch.__version__}, transformers {transformers.__version__}"
    (ok if supported else fail)(
        detail if supported else f"{detail}: only Apple silicon macOS and Linux x86-64 are supported"
    )
    ram = psutil.virtual_memory().total / GiB
    print(f"       memory: {ram:.1f} GiB installed (8 GiB is the minimum)", flush=True)


def check_classifier() -> None:
    model = classifier.build()
    text = "Parcel left the depot two days ago and has not moved since"
    first = classifier.classify(model, text)
    second = classifier.classify(model, text)
    total = sum(first.values())
    if abs(total - 1.0) > 1e-5:
        fail(f"classifier: probabilities add up to {total:.6f}, expected 1")
        return
    if first != second:
        fail("classifier: the same input gave two different answers")
        return
    label = max(first, key=first.get)
    ok(f"classifier: one forward pass, one answer -> {label} ({first[label]:.2f}); same input, same answer")


def check_generator() -> None:
    print(f"       text generator: {MODEL_ID} at revision {MODEL_REVISION[:7]} (first run downloads about 1 GiB)", flush=True)
    t0 = time.perf_counter()
    tokenizer, model = generator.load()
    print(f"       loaded in {time.perf_counter() - t0:.1f} s", flush=True)
    result = generator.run_request(tokenizer, model, "Say hello in five words.", new_tokens=8)
    if result["new_tokens"] != 8 or not result["text"].strip():
        fail(f"generator: expected 8 new tokens of text, got {result['new_tokens']} tokens: {result['text']!r}")
        return
    ok(f"generator: {result['prompt_tokens']} tokens in, {result['new_tokens']} tokens out -> {result['text'].strip()!r}")


def main() -> int:
    check_machine()
    for step in (check_classifier, check_generator):
        try:
            step()
        except Exception as exc:  # report, do not hide, then keep going
            fail(f"{step.__name__.removeprefix('check_')}: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\nNOT READY: {len(failures)} step(s) failed. See the troubleshooting list on the Environment page.")
        return 1
    print("\nREADY: the classifier and the text generator both ran.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
