"""Hide passwords and keys typed into commands before they are indexed or shown.

Best effort: it knows common option and variable names and well-known key formats, so
a bare password in an unusual place still gets through. The raw chat stores and
their archived copies are not touched.
"""

from __future__ import annotations

import re

MASK = "[masked]"
_NAME = (r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{0,40}?(?:password|passwd|passphrase|secret|token|api[_-]?key|"
         r"access[_-]?key|private[_-]?key|auth[_-]?key|credential)[A-Za-z0-9_-]{0,40}"
         r"|(?<![A-Za-z0-9_-])(?:-{0,2}|[A-Za-z0-9_-]{1,40}[_-])pass(?![A-Za-z0-9_-])"
         r"|(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{1,40}[_-]pwd(?![A-Za-z0-9_-])")
_VALUE = r"(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"'&;|,)}]+)"
_NAMED_RE = re.compile(rf"({_NAME})(\\?[\"']?(?:\s*:(?!:)\s*|\s+=\s*|=)\\?|\s+)({_VALUE})", re.IGNORECASE)
_AUTH_RE = re.compile(r"(authorization\\?[\"']?\s*[:=]\s*\\?[\"']?)((?:[a-z]+[ \t]+)?)([^\s\"']+)", re.IGNORECASE)
_BEARER_RE = re.compile(r"(\bbearer\s+)([A-Za-z0-9._~+/=-]{8,})", re.IGNORECASE)
_URL_RE = re.compile(r"(://[^\s:/@\"']{0,200}:)([^\s/\"']{1,500})(?=@)")
_LOGIN_RE = re.compile(r"(\bcurl\b[^\n|;]{0,500}?\s(?:-[A-Za-z]{0,10}u|--user)[ =]?[\"']?[^\s:\"']{1,100}:)([^\s\"']+)")
_SSHPASS_RE = re.compile(rf"(\bsshpass\s+-p\s*)({_VALUE})")
# Tools whose short option or attached value is a password.
_LOGIN_P_RE = re.compile(rf"((?<![\w./-])login(?=\s)[^\n|;&]{{0,300}}?\s-p[ =]?"
                         rf"(?!(?:rint0?|rintf|ath|rune|erm)\b))({_VALUE})")
_MYSQL_P_RE = re.compile(rf"((?:(?<![\w./-])|(?<=bin/))(?:mysql|mariadb)[\w-]{{0,20}}(?=\s)[^\n|;&]{{0,300}}?\s-p"
                         rf"(?!(?:rint0?|rintf|ath|rune|erm)\b))({_VALUE})")
_REDIS_A_RE = re.compile(rf"(\bredis-cli\b[^\n|;&]{{0,300}}?\s-a\s+)({_VALUE})")
_COOKIE_RE = re.compile(r"(\bcookie\\?[\"']?\s*:\s*)([^\s\"'=]+=[^\"'\n]+)", re.IGNORECASE)
_PEM_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.DOTALL)
_KNOWN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|glpat-[\w-]{16,}"
    r"|xox[abprs]-[\w-]{10,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*)")
# Names that talk about a secret without holding one (--token-file, max_tokens=500).
_NOT_SECRET_RE = re.compile(r"--?no-.*|.*(?:tokens|stdin|prompt|file|path|dir|url|name|type|count|limit)\Z", re.IGNORECASE)
# "token: refresh it" is prose; "token: abc" closing a line or a string is a value.
_VALUE_END_RE = re.compile(r"[ \t]*(?:\Z|[\n\"',}\\#])")
_KEY_FILE_RE = re.compile(r"[\"']?(?:[~.]{0,2}/|[\w.-]+\.(?:pem|key|json)\b)", re.IGNORECASE)
# A variable, a placeholder or a plain setting gives nothing away.
_HARMLESS_RE = re.compile(r"[\"']?(?:\$|<|%\w|\[masked\]|(?:true|false|none|null|\d{1,4})[\"']?\Z)", re.IGNORECASE)


def _mask_named(match: re.Match[str]) -> str:
    name, gap, value = match.groups()
    # Without = or :, only an option takes the next word as its value.
    if gap.isspace() and (not name.startswith("-") or value.startswith("-")):
        return match.group(0)
    if _NOT_SECRET_RE.fullmatch(name) or _HARMLESS_RE.match(value):
        return match.group(0)
    if ":" in gap and gap[-1].isspace() and value[0] not in "\"'" \
            and not _VALUE_END_RE.match(match.string, match.end()):
        return match.group(0)
    if re.search(r"private[_-]?key|credential", name, re.IGNORECASE) and _KEY_FILE_RE.match(value):
        return match.group(0)
    return f"{name}{gap}{MASK}"


def _mask_value(match: re.Match[str]) -> str:
    *kept, value = match.groups()
    return match.group(0) if _HARMLESS_RE.match(value) else "".join(kept) + MASK


def mask_secrets(text: str) -> str:
    text = _PEM_RE.sub(MASK, text)
    for pattern in (_AUTH_RE, _BEARER_RE, _URL_RE, _LOGIN_RE, _SSHPASS_RE, _LOGIN_P_RE, _MYSQL_P_RE,
                    _REDIS_A_RE, _COOKIE_RE):
        text = pattern.sub(_mask_value, text)
    return _KNOWN_RE.sub(MASK, _NAMED_RE.sub(_mask_named, text))
