# Temporal hints benchmark (SDK-961)

Measures how well graph extraction turns dates in text into `Timestamp` nodes, with and without the date hints Cognee adds to the default graph prompt. It runs Cognee's real chunker and extraction call over hand-labelled corpora and scores the `Timestamp` nodes the LLM returns against the labels.

## Scripts

- `prepare.py` downloads 11 labelled corpora (WikiWars, TimeBank, AQUAINT, TE3-Platinum, TCR, MEANTIME in four languages, AncientTimes, German WikiWars) into `data/documents.jsonl`, and four unlabelled texts (two novels, a travel journal and a Wikipedia article) into `data/sanity.jsonl`.
- `run.py` chunks each document and runs extraction on every chunk with one variant, `none` (no date hints) or `cognee` (the hints of the Cognee checkout being run). It appends the returned `Timestamp` names to `results/<variant>-<chunk_size>-run<n>.jsonl` and resumes an interrupted run.
- `score.py` prints, for every file in `results/`, the precision, the labelled dates found, and the year-less labelled dates found, per corpus. `corrections.json` fixes label errors found by hand.
- `sanity.py` counts the `Timestamp` nodes made on the unlabelled texts. Any `Timestamp` in the novels is wrong (they state no calendar date); in the other two, look for years taken from quantities ("2300 feet").

## Running

Run from this folder. `run.py` calls the LLM configured in the repository's `.env`, so every run costs tokens.

```bash
uv run python prepare.py
uv run python run.py --variant cognee --chunk-size 4096 --run 1
uv run python run.py --variant cognee --chunk-size 4096 --documents sanity
uv run python score.py
uv run python sanity.py
uv run python sanity.py --list cognee-4096-run1
```

`run.py` passes the hints from `document_temporal_hints` to the extraction call untouched, so it measures whichever Cognee revision Python imports. To measure an older revision, check it out in a worktree, put that first on `PYTHONPATH`, and tag the results file with the revision:

```bash
git worktree add --detach ../old-cognee 3fc7e0546
PYTHONPATH=../old-cognee uv run python run.py --variant cognee --chunk-size 4096 --tag 3fc7e05
```

This writes `results/cognee-3fc7e05-4096-run1.jsonl`.

## Results

One run each with `gpt-6-luna`, old = the resolved hint lines of `3fc7e0546`, new = unresolved date hints plus year context. "Right / wrong" counts the returned `Timestamp` nodes, and precision is the right share of them; "found" counts the labelled dates returned, and "found %" is their share of all labelled dates.

4096-token chunks (the default):

| Corpus | Precision, old → new | Found %, old → new | Right / wrong, old → new | Found, old → new |
|---|---|---|---|---|
| WikiWars | 93.9% → 97.3% | 79.8% → 91.8% | 1,050 / 68 → 1,209 / 34 | 1,160 → 1,335 of 1,454 |
| WikiWars German | 95.1% → 98.1% | 84.9% → 93.3% | 1,118 / 58 → 1,225 / 24 | 1,198 → 1,316 of 1,411 |
| TimeBank | 75.3% → 94.3% | 21.6% → 23.0% | 110 / 36 → 116 / 7 | 124 → 132 of 574 |
| AQUAINT | 68.3% → 82.9% | 19.3% → 19.9% | 56 / 26 → 58 / 12 | 57 → 59 of 296 |
| TE3-Platinum | 69.7% → 88.9% | 37.7% → 39.3% | 23 / 10 → 24 / 3 | 23 → 24 of 61 |
| All 11 corpora | 77.2% → 82.1% | 60.5% → 67.5% | 2,585 / 763 → 2,878 / 629 | 2,805 → 3,128 of 4,635 |

512-token chunks, where most dates need context from earlier chunks:

| Corpus | Precision, old → new | Found %, old → new | Right / wrong, old → new | Found, old → new |
|---|---|---|---|---|
| WikiWars | 93.3% → 98.2% | 89.1% → 95.6% | 1,401 / 101 → 1,503 / 28 | 1,500 → 1,610 of 1,684 |
| WikiWars German | 91.5% → 95.6% | 76.8% → 91.1% | 1,226 / 114 → 1,464 / 68 | 1,279 → 1,517 of 1,665 |
| All 11 corpora | 77.4% → 82.9% | 62.1% → 69.4% | 3,058 / 892 → 3,431 / 707 | 3,240 → 3,623 of 5,221 |

Sanity texts, `Timestamp` nodes made (old → new, 4096 / 512 tokens): Great Expectations 13 → 1 / 13 → 1 (the one left is the edition year 1867), Alice 0 → 0. In the Beagle journal and the Chernobyl article the old hints turned quantities ("2300 feet", "1000 MW") into years; the new prompt lets the model see the unit and reject them.

Known limits: the news corpora (TimeBank, AQUAINT, Platinum, TCR, MEANTIME) date most events relative to the publication date, which Cognee does not have yet, so few of their dates are found; MEANTIME and TCR labels are also unreliable. The model sometimes writes ancient years unpadded (`68-04` instead of `0068-04`), which costs AncientTimes points in single runs.

Prompt tokens grow with the number of chunks, not with how many dates a text has: the year context lists at most five numbers per chunk. War and Peace (770k tokens) costs 180k more prompt tokens at 4096-token chunks (200k → 380k) and 1.24M more at 512 (1.58M → 2.82M).
