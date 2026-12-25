"""Supplied: a byte-level toy vocabulary and the text buffer that makes streaming safe. Module 4.

A character such as the e with an accent takes 2 bytes in UTF-8, and an emoji takes 4. A vocabulary that
splits text into bytes, as a real byte-level tokenizer sometimes does, can hand you half a character.
TextBuffer holds that half back until the rest arrives.
"""

BYTE_EOS_IDS = (256, 257)


class ByteVocab:
    """Ids 0 to 255 are the 256 byte values. 256 and 257 are two end-of-sequence ids."""

    eos_ids = BYTE_EOS_IDS

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        """Decode all the ids at once. A half character at the end becomes U+FFFD."""
        data = bytes(i for i in ids if i < 256)
        return data.decode("utf-8", errors="replace")

    def decode_one(self, token_id):
        """What you get from decoding ONE token on its own: the mistake streaming must avoid."""
        return self.decode([token_id])


class TextBuffer:
    """Turn a stream of token ids into a stream of finished text.

    push(token_id) returns the new text that is safe to show, or "" while a character is incomplete.
    flush() returns whatever is still held back, once the stream is over.
    """

    def __init__(self, decode):
        self.decode = decode  # a function from a list of ids to text
        self.ids = []
        self.shown = 0  # characters already returned

    def push(self, token_id):
        self.ids.append(token_id)
        text = self.decode(self.ids)
        if text.endswith("\ufffd"):  # the last character is still incomplete: hold it back
            return ""
        piece = text[self.shown:]
        self.shown = len(text)
        return piece

    def flush(self):
        text = self.decode(self.ids)
        piece = text[self.shown:]
        self.shown = len(text)
        return piece
