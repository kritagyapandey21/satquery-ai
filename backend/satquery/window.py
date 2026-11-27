"""Time windows asked for in a question ("last year", "since 2018", "between 2019 and 2023")."""

from __future__ import annotations

import re

_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20}
_YEAR = r"((?:19|20)\d{2})"

# Questions about change over a period, even without "over the years".
CHANGE_PERIOD = re.compile(
    r"\b(what|how much|how many)\b.*\b(changed?|changes|built|constructed|new)\b"
    r"|\b(last|past|previous|this)\s+(\d+\s+|[a-z]+\s+)?(years?|decades?|months?)\b"
    r"|\brecent(ly)?\b|\bsince\s+(19|20)\d{2}\b|\bbetween\s+(19|20)\d{2}\b|\bfrom\s+(19|20)\d{2}\b")


def time_window(question: str, latest: int) -> tuple[int, int] | None:
    """(start year, end year) the question asks about, or None for the whole record."""
    text = question.lower()
    m = (re.search(rf"\bbetween\s+{_YEAR}\s+(?:and|to|-)\s+{_YEAR}", text)
         or re.search(rf"\bfrom\s+{_YEAR}\s+(?:to|until|till|-)\s+{_YEAR}", text)
         or re.search(rf"\b{_YEAR}\s*(?:-|to)\s*{_YEAR}\b", text))
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return a, min(b, latest)
    m = re.search(rf"\b(?:since|after|from)\s+{_YEAR}", text)
    if m:
        return min(int(m.group(1)), latest - 1), latest
    m = re.search(r"\b(?:last|past|previous)\s+(\d+|[a-z]+)\s+years?\b", text)
    if m:
        word = m.group(1)
        n = int(word) if word.isdigit() else _NUMBERS.get(word)
        if n:
            return latest - n, latest
    if re.search(r"\b(?:last|past|previous)\s+decade\b", text):
        return latest - 10, latest
    if re.search(r"\b(?:last|past|previous|this)\s+(?:year|12 months|twelve months)\b|\brecent(?:ly)?\b", text):
        return latest - 1, latest
    return None


def latest_analysis_year(today=None) -> int:
    """The newest year with a dry-season (Jan-Apr) scene available."""
    import datetime as dt

    today = today or dt.date.today()
    return today.year if today.month > 4 else today.year - 1
