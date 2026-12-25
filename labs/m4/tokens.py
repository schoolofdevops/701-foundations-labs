"""Turn a chat into token ids with the course model's tokenizer, and count them. Loads the tokenizer only.

Run from the labs folder:  uv run python m4/tokens.py
"""

from inferlab import adapter

tokenizer = adapter.load_tokenizer()
question = "Say hello in five words."

text = adapter.chat_text(tokenizer, question)
print("what the model receives (the chat template wraps your message):")
print(text)
print("-" * 40)

ids = adapter.chat_ids(tokenizer, question)
plain = tokenizer.encode(question)
print(f"your message alone:  {len(plain)} tokens")
print(f"inside the template: {len(ids)} tokens")
print(f"first 8 ids: {ids[:8]}, then {tokenizer.convert_ids_to_tokens(ids[:8])}")
print("-" * 40)

for word in ["tokenization", "antidisestablishmentarianism", "\U0001fae0"]:
    pieces = tokenizer.encode(word)
    print(f"{word!r}: {len(pieces)} tokens, ids {pieces}")
    print(f"    decoded one at a time: {[tokenizer.decode([i]) for i in pieces]}")
print("-" * 40)
print(f"end-of-sequence id the tokenizer names: {tokenizer.eos_token_id} ({tokenizer.eos_token})")
