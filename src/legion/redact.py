"""Secret redaction for files that leave the machine: one scrubber for every Legion path that
writes run output somewhere others read it (a worker's kept Trials and exports, `legion export`,
a verifier's secrets).

- `secret_forms(values)`: each secret as it can appear in a file: as written; JSON-escaped (ASCII
  or not), and escaped twice (a JSON string inside JSON); as `repr()` and `ascii()` write it
  (backslashes, quotes, newlines, non-ASCII), also inside a single-quoted repr (a `'` escaped)
  and JSON-escaped (an exception's `{value!r}` in Harbor's result.json); URL-encoded; and as Harbor masks it in a config
  (`redact_sensitive_value`: 4 characters, `****`, 3 characters). Values shorter than MIN_SECRET
  are left alone: they would match ordinary text.
- `Scrubber(forms, extra)`: one compiled pattern, longest form first, so a secret that is a
  prefix or substring of a longer one never cuts the longer one; plus Harbor's quoted masks and
  `extra` patterns (the export's token shapes). `sub()` replaces in bytes; `stream()` scrubs a
  file in CHUNK pieces, replacing nothing that starts within the longest form of a piece's end
  until the next piece is read, so no secret across a boundary survives.
- `scrub(data, secrets)`, `write_scrubbed(path, data, secrets)` (through a temporary file removed
  on failure) and `scrub_file(path, secrets)` (in place). A file larger than `max_bytes()`
  (LEGION_REDACT_MAX_BYTES, default 1 GiB) is never kept unscrubbed: these raise TooLarge, and
  callers drop the file.
- `safe_file(root, rel)` and `safe_files(src, names)`: regular files inside a folder, never
  through a symlink at any level.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import urllib.parse
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from harbor.utils.env import redact_sensitive_value

log = logging.getLogger(__name__)

REDACTED = "[redacted]"
MIN_SECRET = 8  # shorter values are not replaced: they would match ordinary text
CHUNK = 1 << 20  # bytes a file is scrubbed in at a time
TMP_SUFFIX = ".legion-tmp"  # a file being written; never synced (adapters/harbor.py)
NAME_MAX = 255  # bytes in a file name (Linux, macOS)
MAX_BYTES = 1 << 30  # default LEGION_REDACT_MAX_BYTES
LOOKBEHIND = 2  # bytes an extra pattern may look back (`(?<=\\n)`): kept across pieces
# Harbor's mask of a secret env value it cannot template, as a JSON string
MASKED = re.compile(rb'"[^"\\\s]{0,4}\*{4}[^"\\\s]{0,3}"')


class TooLarge(OSError):
    """A file over max_bytes(): it is dropped, never kept unscrubbed."""


def max_bytes() -> int:
    try:
        return int(os.environ.get("LEGION_REDACT_MAX_BYTES") or MAX_BYTES)
    except ValueError:
        return MAX_BYTES


def secret_forms(secrets: Iterable[str]) -> list[bytes]:
    """Each secret as it can appear in a file (module docstring), longest first."""
    forms: set[str] = set()
    for s in secrets:
        if len(s) < MIN_SECRET:  # before escaping: an escape can make a short value long
            continue
        once, raw = json.dumps(s)[1:-1], json.dumps(s, ensure_ascii=False)[1:-1]
        forms |= {s, once, raw, json.dumps(once)[1:-1], json.dumps(raw, ensure_ascii=False)[1:-1],
                  repr(s)[1:-1], ascii(s)[1:-1], urllib.parse.quote(s, safe="")}
        # as repr() writes it inside a single-quoted repr (a `'` escaped), as in an exception's
        # repr; each also JSON-escaped (an error's {value!r} in a JSON string)
        single = (repr('"' + s)[2:-1], ascii('"' + s)[2:-1])
        forms |= set(single)
        for quoted in (repr(s)[1:-1], ascii(s)[1:-1], *single):
            forms |= {json.dumps(quoted)[1:-1], json.dumps(quoted, ensure_ascii=False)[1:-1]}
        if (masked := redact_sensitive_value(s)) != "****":  # Harbor's mask, also JSON-escaped
            forms |= {masked, json.dumps(masked)[1:-1],
                      json.dumps(masked, ensure_ascii=False)[1:-1]}
    return sorted((f.encode() for f in forms if len(f) >= MIN_SECRET and f != "****"),
                  key=lambda f: (-len(f), f))


def as_forms(secrets: Iterable[str] | Iterable[bytes]) -> list[bytes]:
    """secret_forms(secrets), unless `secrets` is such a list already."""
    secrets = list(secrets)
    return secrets if all(isinstance(f, bytes) for f in secrets) else secret_forms(secrets)


def open_regular(src: Path) -> Any:
    """`src` opened for reading if it is a regular file: never through a link, and without
    blocking on a FIFO or device swapped in (O_NONBLOCK; the type is checked on the open fd)."""
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{src} is not a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _replace(match: re.Match[bytes]) -> bytes:
    text = match.group()
    return f'"{REDACTED}"'.encode() if text.startswith(b'"') and MASKED.fullmatch(text) \
        else REDACTED.encode()


class Scrubber:
    """One compiled scrub: every secret form (longest first), Harbor's masks and `extra`
    patterns. `keep`: how far from the end of a piece a match must start to be replaced
    before the next piece is read: the longest form, and at least 256 bytes, which an `extra`
    pattern of unbounded length relies on (one that may run longer is held until it ends).
    The forms and masks are literal; an `extra` pattern that needs flags scopes them inline
    (`(?i:...)`), since the patterns are joined into one."""

    def __init__(self, forms: list[bytes], extra: Iterable[bytes] = ()) -> None:
        self.pattern = re.compile(b"|".join(
            [*(re.escape(f) for f in forms), *extra, MASKED.pattern]))
        self.keep = max([len(f) for f in forms] + [256])

    @classmethod
    def of(cls, secrets: Scrubber | Iterable[str] | Iterable[bytes]) -> Scrubber:
        return secrets if isinstance(secrets, Scrubber) else cls(as_forms(secrets))

    def sub(self, data: bytes) -> bytes:
        return self.pattern.sub(_replace, data)

    def _sub_from(self, text: bytes, pos: int) -> bytes:
        """sub() of text[pos:], with text[:pos] seen only as context (lookbehind)."""
        done, parts = pos, []
        for m in self.pattern.finditer(text, pos):
            parts += [text[done:m.start()], _replace(m)]
            done = m.end()
        parts.append(text[done:])
        return b"".join(parts)

    def stream(self, src: Path, out: Any) -> None:
        """sub() of a regular file (open_regular) in CHUNK pieces; TooLarge past max_bytes().
        Before the end, a match is replaced only when it starts more than `keep` bytes before
        the end of what was read and ends at least two bytes before it (a trailing `\\` may
        start an escape); anything else waits for the next piece. The last LOOKBEHIND bytes
        written stay as context, so a pattern that looks back sees what preceded a piece."""
        with open_regular(src) as f:
            info = os.fstat(f.fileno())
            if info.st_size > (limit_bytes := max_bytes()):
                raise TooLarge(f"{src}: {info.st_size} bytes, over {limit_bytes}")
            context, buf, read = b"", b"", 0
            while chunk := f.read(CHUNK):
                read += len(chunk)
                if read > limit_bytes:  # it grew while being read
                    raise TooLarge(f"{src}: over {limit_bytes} bytes")
                text = context + buf + chunk
                start = len(context)
                limit, done, parts, held = len(text) - self.keep, start, [], None
                for m in self.pattern.finditer(text, start):
                    if m.start() >= limit or m.end() >= len(text) - 1:
                        # it may go on in the next piece (an unbounded token shape, a longer
                        # form): nothing from here on is replaced or written yet
                        held = m.start() if m.start() < limit else None
                        break
                    parts += [text[done:m.start()], _replace(m)]
                    done = m.end()
                cut = held if held is not None else max(done, limit)
                parts.append(text[done:cut])
                out.write(b"".join(parts))
                context, buf = text[:cut][-LOOKBEHIND:], text[cut:]
            out.write(self._sub_from(context + buf, len(context)))

    def found(self, src: Path, bounded: bool = False) -> bool:
        """Whether the file holds anything sub() would replace (read in pieces, each searched
        with the previous piece's end as overlap; its first LOOKBEHIND bytes, already
        searched, serve only as lookbehind context). `bounded`: TooLarge past max_bytes(), as
        stream(), so a file that scrub_file() would drop is never scanned to its end."""
        limit_bytes = max_bytes() if bounded else None
        with open_regular(src) as f:
            if limit_bytes is not None and os.fstat(f.fileno()).st_size > limit_bytes:
                raise TooLarge(f"{src}: over {limit_bytes} bytes")
            tail, pos, read = b"", 0, 0
            while chunk := f.read(CHUNK):
                read += len(chunk)
                if limit_bytes is not None and read > limit_bytes:  # it grew while being read
                    raise TooLarge(f"{src}: over {limit_bytes} bytes")
                buf = tail + chunk
                if self.pattern.search(buf, pos):
                    return True
                keep = self.keep + LOOKBEHIND
                tail, pos = (buf[-keep:], LOOKBEHIND) if len(buf) > keep else (buf, pos)
        return False


def scrub(data: bytes, secrets: Scrubber | Iterable[str] | Iterable[bytes]) -> bytes:
    """`data` with every form of every secret and any Harbor mask replaced by REDACTED."""
    return Scrubber.of(secrets).sub(data)


def write_scrubbed(path: Path, data: bytes | Path,
                   secrets: Scrubber | Iterable[str] | Iterable[bytes]) -> None:
    """`data` (bytes, or a file read in pieces) scrubbed into `path`, never through a link,
    through a TMP_SUFFIX file that is removed if the write fails (TooLarge included)."""
    scrubber = Scrubber.of(secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as out:
            if isinstance(data, Path):
                scrubber.stream(data, out)
            else:
                out.write(scrubber.sub(data))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _temporary(path: Path) -> Path:
    """`path`'s TMP_SUFFIX file: its name plus the suffix, or a short name from its hash when that
    would be longer than a file name may be (NAME_MAX)."""
    name = path.name + TMP_SUFFIX
    if len(os.fsencode(name)) > NAME_MAX:
        name = f".{hashlib.sha256(os.fsencode(path.name)).hexdigest()[:16]}{TMP_SUFFIX}"
    return path.with_name(name)


def scrub_file(path: Path, secrets: Scrubber | Iterable[str] | Iterable[bytes]) -> None:
    """`path` scrubbed in place (atomically). A file over max_bytes() is deleted and TooLarge
    raised: it never stays unscrubbed."""
    try:
        write_scrubbed(path, path, secrets)
    except TooLarge:
        path.unlink(missing_ok=True)
        raise


def safe_file(root: Path, rel: str | Path) -> Path | None:
    """`root / rel` when it is a regular file inside `root`: no absolute path, no `..`, no
    symlink at any level; else None."""
    rel = Path(rel)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        return None
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            return None
    base = root.resolve()
    return path if path.is_file() and path.resolve().is_relative_to(base) else None


def safe_files(src: Path, names: Iterable[str]) -> list[Path]:
    """The regular files `names` select under `src` (a `*` part matches one level; a folder
    gives every file in it), never through a symlink at any level and never outside `src`."""
    base = src.resolve()
    out: list[Path] = []
    for name in names:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            continue
        level = [src]
        for part in Path(name).parts:
            matches = []
            for folder in level:
                if folder.is_symlink() or not folder.is_dir():
                    continue
                found = sorted(folder.glob(part)) if "*" in part else [folder / part]
                matches += [p for p in found if not p.is_symlink() and p.exists()]
            level = matches
        for path in level:
            if path.is_file():
                out.append(path)
                continue
            for top, dirs, files in os.walk(path, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not (Path(top) / d).is_symlink())
                out += [Path(top) / f for f in sorted(files)
                        if not (Path(top) / f).is_symlink() and (Path(top) / f).is_file()]
    return [p for p in dict.fromkeys(out) if p.resolve().is_relative_to(base)]


def copy_scrubbed(src: Path, dest: Path, names: Iterable[str],
                  secrets: Scrubber | Iterable[str] | Iterable[bytes],
                  skip: Callable[[Path], bool] | None = None) -> list[Path]:
    """safe_files(src, names) written scrubbed to the same places under `dest`, except those
    whose path relative to `src` `skip` names. A file over max_bytes() is dropped (logged);
    returns the dropped ones."""
    scrubber, dropped, root = Scrubber.of(secrets), [], dest.resolve()
    for file in safe_files(src, names):
        if skip is not None and skip(file.relative_to(src)):
            continue
        target = dest / file.relative_to(src)
        if not target.resolve().is_relative_to(root):  # a link already in `dest`
            log.warning("not kept: %s leads out of %s", target, dest)
            continue
        try:
            write_scrubbed(target, file, scrubber)
        except TooLarge as e:
            log.warning("not kept: %s", e)
            dropped.append(file)
    return dropped
