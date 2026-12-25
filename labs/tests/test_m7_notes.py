"""Checks that you wrote your two lines in m7/notes.md. The words are yours: only the form is checked."""

import os

import pytest

NOTES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "m7", "notes.md")


def _line(prefix):
    with open(NOTES) as f:
        for line in f:
            if line.startswith(prefix):
                return line[len(prefix):].strip()
    return None


def test_notes_have_your_two_lines():
    for prefix in ("mine:", "cause:"):
        text = _line(prefix)
        if text is None:
            pytest.fail(f"notes: m7/notes.md has no line that starts with '{prefix}'", pytrace=False)
        if len(text.split()) < 4:
            pytest.fail(f"notes: write at least a short sentence after '{prefix}' in m7/notes.md", pytrace=False)
