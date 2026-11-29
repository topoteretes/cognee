"""Split a project's memory file (``CLAUDE.md``, ``AGENTS.md``, a ``.mdc`` rule, ...)
into statements, without a model.

A statement is one bullet, one numbered item or one paragraph. It carries the headings
above it (``section``), the lines it came from and, as ``context``, the fenced code
blocks and tables that follow it. What is not a statement:

- headings, blank lines, horizontal rules and HTML comments;
- front matter (a leading ``---`` block): metadata of the file, returned apart;
- a line that ends with ``:`` and is followed by a list ("Never import these:"): it is
  the lead-in of the items below and becomes part of each item's sentence, so an item
  is still a sentence on its own;
- fenced code and tables: context of the statement before them in the same section. One
  with no statement before it is dropped (``code_block``, ``table``);
- an ``@path`` import line (``import``), a line that is only links (``link_only``) and a
  single word with no lead-in (``fragment``): dropped, each with its reason.
"""

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_ITEM = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.*)$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
_CHECKBOX = re.compile(r"^\[[ xX]\]\s+")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_IMPORT = re.compile(r"^@\S+$")


@dataclass(frozen=True, slots=True)
class Statement:
    """One statement of a memory file.

    ``text`` is the statement as written, on one line, without its list marker.
    ``lead_in`` are the lines ending in ``:`` it stands under, outermost first, and
    ``sentence`` reads them together. ``lines`` is the 1-based inclusive range of
    ``text`` in the file.
    """

    file: str
    text: str
    section: tuple[str, ...]
    lines: tuple[int, int]
    lead_in: tuple[str, ...] = ()
    context: str = ""

    @property
    def sentence(self) -> str:
        return " ".join([*(f"{lead}:" for lead in self.lead_in), self.text])


@dataclass(frozen=True, slots=True)
class DroppedBlock:
    """A block of a memory file that is no statement, and why."""

    file: str
    lines: tuple[int, int]
    text: str
    reason: str


@dataclass(frozen=True, slots=True)
class SplitFile:
    path: str
    front_matter: dict[str, str]
    statements: tuple[Statement, ...]
    dropped: tuple[DroppedBlock, ...]


def normalize_path(path: str) -> str:
    """A memory file's path as the import keys it: forward slashes, no leading ``./``."""
    normalized = path.strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.lstrip("/")


def _front_matter(lines: list[str]) -> tuple[dict[str, str], int]:
    """The ``key: value`` pairs of a leading ``---`` block and the index of the line after it."""
    if not lines or lines[0].strip() != "---":
        return {}, 0
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            pairs = {}
            for line in lines[1:end]:
                key, separator, value = line.partition(":")
                if separator and key.strip():
                    pairs[key.strip()] = value.strip().strip("\"'")
            return pairs, end + 1
    return {}, 0


def _drop_reason(text: str, has_lead_in: bool) -> str | None:
    if _IMPORT.match(text):
        return "import"
    words = _WORD.findall(_URL.sub(" ", _LINK.sub(" ", text)))
    if not any(re.search(r"[A-Za-z]", word) for word in words):
        return "link_only"
    if len(words) < 2 and not has_lead_in:
        return "fragment"
    return None


def split_memory_file(path: str, content: str) -> SplitFile:
    """The statements of one memory file, in file order, and the blocks left out."""
    file = normalize_path(path)
    lines = content.splitlines()
    front_matter, first = _front_matter(lines)

    statements: list[Statement] = []
    dropped: list[DroppedBlock] = []
    headings: list[tuple[int, str]] = []
    # (indent, text) of the lead-ins the next items stand under; a paragraph's is -1.
    lead_ins: list[tuple[int, str]] = []
    # Index in ``statements`` of the statement context attaches to; None after a heading.
    last_statement: int | None = None
    # The open block: [kind, indent, first line number, text lines].
    block: list | None = None

    def next_item_indent(index: int) -> int | None:
        """The indent of the list item that is the next non-blank line, if it is one."""
        for line in lines[index:]:
            if line.strip():
                item = _ITEM.match(line)
                return len(item.group(1).expandtabs(4)) if item else None
        return None

    def flush(index: int) -> None:
        """Close the open block; ``index`` is the 0-based line that follows it."""
        nonlocal block, last_statement
        if block is None:
            return
        kind, indent, start, parts = block
        block = None
        text = " ".join(part.strip() for part in parts if part.strip())
        if kind == "item":
            text = _CHECKBOX.sub("", text)
            while lead_ins and lead_ins[-1][0] >= indent:
                lead_ins.pop()
        else:
            lead_ins.clear()
        if not text:
            return
        span = (start, start + len(parts) - 1)
        following = next_item_indent(index)
        if (
            text.endswith(":")
            and following is not None
            and (kind == "paragraph" or following > indent)
        ):
            lead_ins.append((indent if kind == "item" else -1, text[:-1].rstrip()))
            return
        reason = _drop_reason(text, bool(lead_ins))
        if reason:
            dropped.append(DroppedBlock(file, span, text, reason))
            return
        statements.append(
            Statement(
                file=file,
                text=text,
                section=tuple(title for _level, title in headings),
                lines=span,
                lead_in=tuple(lead for _indent, lead in lead_ins),
            )
        )
        last_statement = len(statements) - 1

    def attach(text: str, span: tuple[int, int], reason: str) -> None:
        if last_statement is None:
            dropped.append(DroppedBlock(file, span, text, reason))
            return
        statement = statements[last_statement]
        context = f"{statement.context}\n\n{text}" if statement.context else text
        statements[last_statement] = Statement(
            file=statement.file,
            text=statement.text,
            section=statement.section,
            lines=statement.lines,
            lead_in=statement.lead_in,
            context=context,
        )

    index = first
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        fence = _FENCE.match(line)
        if fence:
            flush(index)
            marker = fence.group(1)
            end = index + 1
            while end < len(lines) and not lines[end].strip().startswith(marker):
                end += 1
            end = min(end, len(lines) - 1)
            attach("\n".join(lines[index : end + 1]), (index + 1, end + 1), "code_block")
            index = end + 1
            continue
        if stripped.startswith("<!--"):
            flush(index)
            while index < len(lines) and "-->" not in lines[index]:
                index += 1
            index += 1
            continue
        if stripped.startswith("|"):
            flush(index)
            end = index
            while end + 1 < len(lines) and lines[end + 1].strip().startswith("|"):
                end += 1
            attach("\n".join(lines[index : end + 1]), (index + 1, end + 1), "table")
            index = end + 1
            continue
        heading = _HEADING.match(line)
        if heading:
            flush(index)
            level = len(heading.group(1))
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading.group(2).strip()))
            lead_ins.clear()
            last_statement = None
        elif not stripped or _RULE.match(line):
            flush(index)
        else:
            item = _ITEM.match(line)
            if item:
                flush(index)
                block = ["item", len(item.group(1).expandtabs(4)), index + 1, [item.group(2)]]
            elif block is not None:
                block[3].append(stripped.lstrip("> "))
            else:
                block = ["paragraph", 0, index + 1, [stripped.lstrip("> ")]]
        index += 1
    flush(len(lines))

    return SplitFile(
        path=file,
        front_matter=front_matter,
        statements=tuple(statements),
        dropped=tuple(dropped),
    )
