"""What a search query and its date bounds mean, shared by the live scan and the index.

A bare word matches anywhere inside a word in the live scan and as a prefix in the
index. A part in double quotes is a phrase: its words must appear whole, next to
each other and in that order. Case is ignored in both, and so are the spacing and
punctuation between the words of a phrase, because the index does not store them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_WORD_RE = re.compile(r"\w+(?:[-']\w+)*", re.UNICODE)
_QUOTED_RE = re.compile(r'"([^"]*)"')
# Letters and digits only, which is how the index splits text (an underscore separates).
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class Phrase(str):
    """A quoted part of a query: its words joined by single spaces."""

    __slots__ = ("pattern",)
    pattern: re.Pattern[str]

    def __new__(cls, words: list[str]) -> Phrase:
        phrase = super().__new__(cls, " ".join(words))
        phrase.pattern = re.compile(
            r"(?<![^\W_])" + r"[\W_]+".join(re.escape(word) for word in words) + r"(?![^\W_])")
        return phrase


def parse_query(query: str) -> list[str]:
    """The terms that must all appear: quoted parts as Phrase, the rest as words.
    A quote that is never closed is ignored."""
    terms: list[str] = []
    for position, part in enumerate(_QUOTED_RE.split(query)):
        if position % 2:
            words = [word.casefold() for word in _TOKEN_RE.findall(part)]
            if words:
                terms.append(Phrase(words))
        else:
            terms += [word.casefold() for word in _WORD_RE.findall(part)]
    return terms


def count(term: str, lowered: str) -> int:
    """How often a term occurs in text that is already casefolded."""
    if isinstance(term, Phrase):
        return sum(1 for _ in term.pattern.finditer(lowered))
    return lowered.count(term)


def find(term: str, lowered: str) -> int:
    """Where a term first occurs in casefolded text, or -1."""
    if isinstance(term, Phrase):
        match = term.pattern.search(lowered)
        return match.start() if match else -1
    return lowered.find(term)


def _folder_key(path: str) -> str:
    """A folder path for comparing: forward slashes, none at the end, and case ignored
    for Windows paths only."""
    path = path.strip().replace("\\", "/")
    path = path.rstrip("/") or path[:1]
    return path.casefold() if re.match(r"[A-Za-z]:|//", path) else path


@dataclass(frozen=True)
class FolderFilter:
    """Sessions that started in `path`, or in a folder below it unless `subfolders` is off."""
    path: str = ""
    subfolders: bool = True

    def __post_init__(self) -> None:
        if self.path.strip() and not re.match(r"/|[A-Za-z]:[\\/]|\\\\", self.path.strip()):
            raise ValueError(f"folder must be an absolute path, got {self.path!r}")

    @property
    def active(self) -> bool:
        return bool(self.path.strip())

    def matches(self, cwd: str | None) -> bool:
        if not self.active:
            return True
        if not cwd:  # the app did not record one
            return False
        wanted, found = _folder_key(self.path), _folder_key(cwd)
        return found == wanted or (self.subfolders and found.startswith(wanted.rstrip("/") + "/"))


def parse_bound(value: str | None, *, end: bool) -> int | None:
    """An ISO date or datetime as epoch milliseconds, UTC unless it names an offset.
    A bare date means the start of that day, or its last millisecond when `end`."""
    if value is None or not value.strip():
        return None
    raw = value.strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        try:
            dt = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO date/datetime: {value!r}") from exc
        if end:
            dt = dt + timedelta(days=1) - timedelta(milliseconds=1)
        return int(dt.timestamp() * 1000)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date/datetime: {value!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def date_range(since: str | None, until: str | None) -> tuple[int | None, int | None]:
    """Both bounds in epoch milliseconds, checked to be in order."""
    since_ms, until_ms = parse_bound(since, end=False), parse_bound(until, end=True)
    if since_ms is not None and until_ms is not None and since_ms > until_ms:
        raise ValueError("since must not be after until")
    return since_ms, until_ms
