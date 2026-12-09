"""Bounded lexical retrieval over a workspace's original frozen documents."""

import json
import re

_MAX_DOCUMENTS = 12
_MAX_TEXT = 1800
_MAX_HITS = 3
_MAX_QUERY_LENGTH = 96
_MAX_QUERY_WORDS = 8
_WORDS = re.compile(r"[a-z0-9]+", re.ASCII)


def _tokens(text):
    return frozenset(_WORDS.findall(text.lower()))


class WorkspaceSearch:
    """Search fixture titles by required words and return their associated text."""

    def __init__(self, documents):
        if not isinstance(documents, list) or not 1 <= len(documents) <= _MAX_DOCUMENTS:
            raise ValueError(f"search_catalog requires 1 to {_MAX_DOCUMENTS} frozen documents")
        indexed = {}
        for doc in documents:
            if not isinstance(doc, dict) or set(doc) != {"id", "title", "text"}:
                raise ValueError("search documents require id, title, and text")
            label, title, content = doc["id"], doc["title"], doc["text"]
            if not isinstance(label, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", label) or label in indexed:
                raise ValueError("search document IDs must be unique lowercase slugs")
            if not isinstance(title, str) or not _tokens(title) or len(title) > _MAX_QUERY_LENGTH:
                raise ValueError("search documents require a short searchable title")
            if not isinstance(content, str) or not 1 <= len(content) <= _MAX_TEXT:
                raise ValueError("search documents require bounded text")
            indexed[label] = (_tokens(title), doc.copy())
        self._documents = tuple(indexed[key] for key in sorted(indexed))

    def search(self, query):
        if len(query) > _MAX_QUERY_LENGTH or not re.fullmatch(r"[A-Za-z0-9 -]+", query):
            raise ValueError(f"query must be plain text of at most {_MAX_QUERY_LENGTH} characters")
        terms = _tokens(query)
        if not 1 <= len(terms) <= _MAX_QUERY_WORDS:
            raise ValueError(f"query must be plain text of at most {_MAX_QUERY_WORDS} distinct words")
        matches = [doc for words, doc in self._documents if terms <= words][:_MAX_HITS]
        return json.dumps(matches, ensure_ascii=False) if matches else "No matching catalog records."
