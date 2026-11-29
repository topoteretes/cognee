"""Splitting a memory file into statements, without a model."""

from cognee.modules.memory_files.split import normalize_path, split_memory_file

CLAUDE_MD = """# Shop

Prices are computed in `shop/pricing`.
The total is rounded last.

@AGENTS.md

## Testing

### Running tests

- Use `uv run pytest`.
- Stop at the first failure
  with `-x`.
* [x] Keep fixtures small.

1. Format with ruff.
2) Then lint.

Run the suite with:

```bash
uv run pytest -q
```

---

[docs](https://example.com/docs)

- ok
"""


def test_bullets_numbered_items_and_paragraphs_are_statements_with_section_and_lines():
    split = split_memory_file("./CLAUDE.md", CLAUDE_MD)

    assert split.path == "CLAUDE.md"
    found = [(s.text, s.section, s.lines) for s in split.statements]
    assert found == [
        ("Prices are computed in `shop/pricing`. The total is rounded last.", ("Shop",), (3, 4)),
        ("Use `uv run pytest`.", ("Shop", "Testing", "Running tests"), (12, 12)),
        (
            "Stop at the first failure with `-x`.",
            ("Shop", "Testing", "Running tests"),
            (13, 14),
        ),
        ("Keep fixtures small.", ("Shop", "Testing", "Running tests"), (15, 15)),
        ("Format with ruff.", ("Shop", "Testing", "Running tests"), (17, 17)),
        ("Then lint.", ("Shop", "Testing", "Running tests"), (18, 18)),
        ("Run the suite with:", ("Shop", "Testing", "Running tests"), (20, 20)),
    ]


def test_a_code_fence_is_context_of_the_statement_before_it_never_a_statement():
    split = split_memory_file("CLAUDE.md", CLAUDE_MD)

    assert split.statements[-1].context == "```bash\nuv run pytest -q\n```"
    assert all("uv run pytest -q" not in statement.text for statement in split.statements)

    orphan = split_memory_file("NOTES.md", "## Setup\n\n```\nmake\n```\n")
    assert orphan.statements == ()
    assert [(block.reason, block.lines) for block in orphan.dropped] == [("code_block", (3, 5))]


def test_boilerplate_is_dropped_with_its_reason():
    split = split_memory_file("CLAUDE.md", CLAUDE_MD)

    assert [(block.reason, block.text, block.lines) for block in split.dropped] == [
        ("import", "@AGENTS.md", (6, 6)),
        ("link_only", "[docs](https://example.com/docs)", (28, 28)),
        ("fragment", "ok", (30, 30)),
    ]


def test_a_heading_closes_the_sections_below_its_level():
    split = split_memory_file("A.md", "# A\n## B\n### C\n- one two\n## D\n- three four\n")

    assert [s.section for s in split.statements] == [("A", "B", "C"), ("A", "D")]


def test_a_line_ending_in_a_colon_before_a_list_is_the_lead_in_of_its_items():
    split = split_memory_file(
        "A.md",
        "Never import these:\n- `os.system`\n- Helpers:\n  - `eval`\n- `exec`\n\nA new paragraph here.\n- plain item\n",
    )

    assert [(s.sentence, s.lead_in) for s in split.statements] == [
        ("Never import these: `os.system`", ("Never import these",)),
        ("Never import these: Helpers: `eval`", ("Never import these", "Helpers")),
        ("Never import these: `exec`", ("Never import these",)),
        ("A new paragraph here.", ()),
        ("plain item", ()),
    ]
    assert split.dropped == ()


def test_mdc_front_matter_is_metadata_not_a_statement():
    split = split_memory_file(
        ".cursor/rules/pricing.mdc",
        '---\ndescription: Pricing rules\nglobs: "shop/pricing/**"\nalwaysApply: false\n---\n\n- Round prices last.\n',
    )

    assert split.front_matter == {
        "description": "Pricing rules",
        "globs": "shop/pricing/**",
        "alwaysApply": "false",
    }
    assert [(s.text, s.lines) for s in split.statements] == [("Round prices last.", (7, 7))]


def test_tables_and_comments_are_not_statements():
    split = split_memory_file(
        "A.md",
        "Commands of the project:\n\n| cmd | does |\n| --- | --- |\n| a | b |\n\n<!-- a note\nfor editors -->\n\nKeep it small.\n",
    )

    assert [s.text for s in split.statements] == ["Commands of the project:", "Keep it small."]
    assert split.statements[0].context.startswith("| cmd | does |")


def test_paths_are_normalized():
    assert normalize_path(".\\shop\\AGENTS.md") == "shop/AGENTS.md"
    assert normalize_path("/CLAUDE.md") == "CLAUDE.md"
