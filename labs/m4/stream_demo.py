"""Stream the bytes of a text with an accent and an emoji, three ways. Uses the supplied buffer only.

Run from the labs folder:  uv run python m4/stream_demo.py
"""

from inferlab.textbuffer import ByteVocab, TextBuffer

vocab = ByteVocab()
text = "caf\u00e9 \U0001f600"
ids = vocab.encode(text)
print(f"text: {text}   ({len(text)} characters, {len(ids)} tokens, one per byte)")

naive = [vocab.decode_one(i) for i in ids]
print(f"\ndecode each token alone: {naive}")
print(f"  joined: {''.join(naive)!r}   <- the accent and the emoji are broken")

buffer = TextBuffer(vocab.decode)
pieces = [buffer.push(i) for i in ids]
pieces.append(buffer.flush())
print(f"\nwith the buffer, what each push returns (flush last): {pieces}")
print(f"  joined: {''.join(pieces)!r}   equal to the text: {''.join(pieces) == text}")
