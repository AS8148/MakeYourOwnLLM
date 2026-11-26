"""Selection-only Magicoder experiment at the official 1,024-token SFT context."""

from functools import cache
from itertools import islice

from nanochat.tokenizer import get_tokenizer

ROW_CAPACITY = 1024 + 1  # The official SFT loader includes the final target token.


@cache
def _tokenizer():
    return get_tokenizer()


def keep(document, _record):
    # One extra token distinguishes an exactly full row from a truncated one.
    _, mask = _tokenizer().render_conversation(document, max_tokens=ROW_CAPACITY + 1)
    return len(mask) <= ROW_CAPACITY and any(islice(mask, 1, None))
