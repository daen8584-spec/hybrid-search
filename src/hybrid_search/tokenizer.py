"""Optional local tokenizer for document chunking and context diagnostics."""

from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path


class ModelTokenizer:
    def __init__(self, path: Path) -> None:
        try:
            tokenizers = import_module("tokenizers")
        except ModuleNotFoundError as error:
            raise ValueError("Install hybrid-search[tokenizer] to use EMBEDDING_TOKENIZER_JSON") from error
        data = path.read_bytes()
        self.identity = hashlib.sha256(data).hexdigest()
        self._tokenizer = tokenizers.Tokenizer.from_str(data.decode("utf-8"))
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count(self, text: str, *, special_tokens: bool = False) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=special_tokens).ids)
