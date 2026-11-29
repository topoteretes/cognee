# docmem

> At work: see [WORK.md](WORK.md) to set up from a fresh clone and run the decision-model evaluation.

Index local documents into **Lance tables written by nanolance**, keeping only vectors and provenance, never the text.
docmem does not need cognee or Ladybug: its store is `docmem/kb.py` (see *The store*).
Questions are answered by reading the cited byte ranges back from the files. Your OpenAI-compatible
server writes the answers.

```
docmem scan  corpus/  ──JSON lines──▶  docmem index --db kb/      (graph + vector tables, written by nanolance)
                                              ▲
docmem ask / docmem eval  ── vector search ───┘ ── file:// offset+length ──▶ text ──▶ your chat model
```

## Setup

```sh
bash tools/work/setup.sh      # .venv with nanolance, cognee-egress and docmem; fetches the embedding model
```

or by hand:

```sh
uv venv && source .venv/bin/activate
uv pip install <nanolance>/bindings/python ../../cognee_egress -e .
```

Everything installed is in `pyproject.toml`: nanolance, cognee-egress (this repository, standard library only),
numpy, pyarrow, pydantic, filelock, fastembed, openai, mwparserfromhell, rdflib and openpyxl, plus their own dependencies,
about 45 packages in all. `azure-identity` is optional (`docmem[entra]`). The repository's `cognee` package is not
installed.

A server behind a corporate TLS proxy: set `DOCMEM_CA_BUNDLE` to the PEM file of the CA certificates to trust for the
calls to `--api-base` (chat and embeddings).

## Use

```sh
docmem scan ~/docs | docmem index --db ~/kb          # first time, and after any edit (only changes are re-embedded)
docmem scan ~/docs | docmem index --db ~/kb --prune  # also forget files deleted from ~/docs

export DOCMEM_API_BASE=https://your-server/v1 DOCMEM_API_KEY=... DOCMEM_MODEL=your-model
docmem ask --db ~/kb "how is the retry budget computed?"
docmem eval --db ~/kb --questions my_questions.jsonl --judge --out report/
docmem stats --db ~/kb
```

- **Key handling:** `--api-base`, `--api-key` and `--model` can replace the environment variables. The key is never written to disk.
- **Embeddings:** local `fastembed:BAAI/bge-small-en-v1.5` by default, no key needed. To embed on your server, create the
  index with `--embed openai:text-embedding-3-small --embed-dims 1536`. `kb/docmem.json` pins the model, since
  questions must be embedded with the same one.
- **ask options:**
  - `-k 6`: passages given to the model.
  - `--context section`: give the whole enclosing section, up to `--max-bytes`.
  - `--rerank 20`: fetch 20 candidates and let the chat model keep the best k.
  - `--no-answer`: retrieval only, no API.
- **Changed files:** every passage's SHA-256 is checked when it is read back. A file changed since indexing shows
  `[CHANGED: re-run scan | index]`, and that passage is not given to the model.

### Multi-hop

A question that needs facts from two or three articles often retrieves only one of them, because one question
embedding lands near one article. With `--hops N` the model may ask for more: if the excerpts lack a fact, it
replies `SEARCH: <query>` lines, `ask` retrieves `--hop-k` passages (default 3) for each query, adds the new ones
(no repeats) and asks again. After N rounds, or once the model answers, it answers from everything gathered, capped
at `--max-passages` (default 10). The number of answer calls is at most N+1. A question answered from the first
passages costs one call, as before. `ask` prints the searches it made. `eval --hops N` also reports the
searches and calls per question, and `llm_calls_per_question`. The default `--hops 0` is unchanged.

## The stream (protocol 1)

One JSON object per line; per document:

```json
{"type":"doc","uri":"file:///…/a.md","sha256":"…","size":696658,"mtime":…,"title":"Afghanistan"}
{"type":"section","uri":"…","path":["Afghanistan","Economy"],"level":2,"offset":81234,"length":5120,"line":290}
{"type":"passage","uri":"…","path":[…],"offset":81260,"length":912,"line":292,"end_line":294,"sha256":"…","text":"…"}
{"type":"end","uri":"…","sections":384,"passages":849}
```

then `{"type":"scan_end","roots":[…],"uris":[…]}`.
- **Byte ranges:** offsets and lengths count bytes of the file as scanned.
- **Text:** a passage carries its `text` for the indexer to embed; the indexer does not keep it.
- **Other scanners:** any program that writes this stream can feed the indexer: a web-docs crawler, a PDF scanner. For
  them `uri` may be `https://…`. The `file://` reader in `ask` is the only part that would need a sibling.

**Cutting:** documents split into heading-path sections. A section's blocks (paragraphs, lists, tables, code fences)
are merged up to `--target-words` (180). A block over `--max-words` (320) is split at sentence ends. A passage never
crosses a heading. Each passage is embedded as `"Doc › Chapter › Section\n\n" + text`.

## What is stored

Per file:
- a `DocFile` node: URI, SHA-256, size, title;
- a `DocSection` node per heading: path, byte range, line;
- a `DocPassage` node per passage: byte range, lines, SHA-256, its section's range.

Edges run passage → section → file. Vectors: one per passage and one per heading path. **No passage text** is
in the graph or the vector table. The test below greps the database for passage sentences and finds none.

## Updates

A passage's identity is (file, SHA-256 of its bytes, occurrence). On a re-run:
- An unchanged file (same hash) is skipped.
- In a changed file, only new passages are embedded.
- Surviving passages get their new offsets, written graph-only with no embedding.
- Vanished passages are deleted from the graph and the vector tables.

## Measured (this sandbox: 4 slow CPU cores, no GPU)

These numbers were taken with docmem 0.1, which stored through cognee (Ladybug graph); the index size row is that
version's. On this repository's `docs/` (13 files, 133 passages) docmem 0.2 indexed in 19.5 s instead of 28.6 s and
answered the 24 retrievals of `examples/parity_questions.txt` in 1.1 s instead of 15.4 s, with identical results
(`tools/parity.py`, 2026-11-29).

Test corpus: `tools/make_wiki_corpus.py` builds 6 markdown files of ~650 KB each (4.0 MB in all). Each holds 8 long
Wikipedia articles, with 2,359 headings in total. `examples/wiki_questions.jsonl` has 30 questions: 22 single-fact,
5 that need two sections, and 3 the corpus cannot answer.

| step | result |
|---|---|
| scan, 6 files | 4,898 passages + 2,359 sections in **1.2 s**; every offset re-read and hash-checked |
| index, local bge-small | **354 s**, 14 passages/s; nearly all of it CPU embedding |
| re-run, nothing changed | 1.2 s of work (plus ~11 s to import cognee) |
| edit near the top of a 700 KB file (shifts every offset) | 1 passage embedded, 848 kept with new offsets, 1 deleted: **4.4 s** |
| `--prune` after deleting a file | 1 file, 440 sections and 798 passages removed: 3.1 s |
| retrieval, 27 answerable questions | hit@1 **0.96**, hit@3 **1.00**, MRR 0.98; 34 ms median per question (warm) |
| index size | Ladybug graph 23 MB, Lance vectors 16 MB, for 4.0 MB of text |

- **Answer quality:** not measured yet. It needs your server: run `docmem eval … --judge`.
- **Mock server:** `tools/mock_openai.py` is a word-overlap stand-in for an OpenAI-compatible server. Against it the chat, rerank,
  judge and remote-embedding paths all ran; its scores mean nothing.
- **Index size:** the index is larger than the text it points to. Most of the graph is cognee's per-node metadata. The
  vectors are float32: 384 × 4 bytes × 7,263.

## Keyword index

`docmem index` also builds a BM25 keyword index beside the vectors, in `<db>/system/databases/docmem_keywords.lancedb`
(nanolance tables; `--no-keywords` skips it). The indexer reads each new passage's text once: its terms and counts go
into postings, and the text is dropped.

```sh
docmem kwsearch --db ~/kb "Riverside College Widnes Ofsted"   # top 10: score, passage id, heading path, uri, line
```

- **Tokens:** lowercase NFKC runs of letters and digits; internal `-`, `'` and `.` are kept (`REQ-1234`, `o'neill`,
  `3.5`); a trailing `'s` is dropped. No stemming, no stop words.
- **Tables:** `kw_passages` (num, passage_id, length, deleted) and `kw_postings` (term, segment, nums, tfs), one postings
  segment per flush. A BTree on `term` makes a search read only its terms' rows.
- **Deletes:** a deleted passage is marked in `kw_passages` and drops out of results at once; its postings are removed
  by compaction.
- **Size:** `python tools/kw_size.py --db ~/kb` compares the keyword tables with the text they cover, and estimates a
  delta and bit-packed layout.
- **Existing indexes:** an index built with `--no-keywords` has no keyword rows for its passages. Index into a new `--db`
  to add them.

## Concepts from an ontology

`docmem ontology load` stores a concept scheme in the index: IPTC Media Topics JSON (retired concepts skipped) or any
SKOS RDF file. Each concept is embedded from its label and definition, and has a `broader` edge to its parent.
`docmem classify` then links each document (and, with `--level both`, each section) to its nearest concepts by the
cosine similarity between its centroid (the normalized mean of its stored passage vectors) and the concept vectors.
Re-running replaces the scheme's `about_concept` edges. Nothing calls an LLM and no source file is read.

```sh
docmem ontology load --db ~/kb --skos mediatopic.json --scheme iptc
docmem classify --db ~/kb --scheme iptc --top 3
docmem concepts --db ~/kb --doc "Some Article"    # scores and ancestor chains
docmem concepts --db ~/kb --tree                  # top two levels, with document counts
docmem ask --db ~/kb --concepts 3 "question"      # add passages of documents sharing a level-2+ concept
```

- `--query-prefix` on `ontology load` embeds the concepts with the bge query instruction. It replaces the stored
  concept vectors for that scheme, so re-load without it to switch back.
- `--concepts N` (on `ask` and `eval`) follows only concepts at level 2 or deeper; broad ones like "sport" are not
  followed.

**Pivot retrieval** (`--pivot N`, on `ask` and `eval`, no LLM) retrieves through a shared idea instead of outward
from the top passages. The concepts the question names (a label occurs in it as whole words, e.g. "viscosity") are
taken first, then the `--pivot-concepts C` (default 2) concepts nearest the question's vector. Passages of the
documents or sections about those concepts are ranked by similarity, and the best passage of each of up to N
documents is added. `--pivot-scheme` limits it to one scheme; `eval` reports the chosen concepts per question as
`pivot_concepts`.

## Wikipedia samples by topic and their category concepts

`docmem scan-wiki --seed-pages FILE` samples the articles that seed pages link to, not random articles. FILE has one
exact index title per line, optionally `title|field` (`examples/engineering_seeds.txt`). Each seed's article links are
the candidates; a redirect is followed once; disambiguation, list / outline / glossary / index pages and pages under
300 words are left out. The sample is stratified by field (equal shares, rounded; a small field's leftover goes to the
others), each article is drawn once, and every doc record carries `"field"`. Without `--seed-pages` the sample is random,
as before. Pool sizes, per-field counts and downloaded MB go to stderr.

`docmem wiki-categories --db DB --cache DIR --out FILE.ttl --depth 2` turns the Wikipedia categories of the indexed
articles into a SKOS concept scheme: each category page is read from the dump, its parents up to `--depth` levels are
added, maintenance categories are dropped and cycles are broken (the closing edge is dropped and counted). Load it with
`docmem ontology load --skos FILE.ttl --scheme NAME`. `FILE.doc_categories.json` (next to the Turtle file) maps each
indexed title to its kept categories, for evaluation. Nothing calls an LLM; category texts are not written to disk.

### Value templates (`--extractor wikiplain/2`)

`wikiplain/1` drops every template, so values written as templates vanish ("throttle between  and  of the  thrust").
`docmem scan-wiki --extractor wikiplain/2` renders the value-bearing ones as their text, as written in the source
(`convert`/`cvt` as "65%" or "10500 lbf", ranges "1000 to 10000 lbf"; `val`, `nowrap`, `nobr`, `frac`, `sfrac`,
`circa`, `lang`, `transl`, `abbr`, `mvar`, `math`, `start date`, `end date`, `dts`, `birth date`, `death date` as
"1969-07-16"). The allow-list and each rule are in `docmem/extract/wikivalues.py`; any other template is stripped
as before, and links inside a rendered template keep their records. `wikiplain/1` stays the default, so existing
indexes are unchanged; a document's `extractor` says which one made its passages.

## Confluence pages (`scan-confluence`)

The Wikipedia trick on your own Confluence: each page version is a document, the index keeps byte ranges and
vectors, and `ask` fetches the version again to read a passage. No page text is stored.

```sh
export DOCMEM_CONFLUENCE_URL=https://confluence.corp.example   # the base of /rest/api; Cloud: https://acme.atlassian.net/wiki
export DOCMEM_CONFLUENCE_TOKEN=...                              # Data Center personal access token (Bearer)
# Cloud instead: DOCMEM_CONFLUENCE_USER=you@corp.example and an API token in DOCMEM_CONFLUENCE_TOKEN (Basic)
docmem scan-confluence --space ENG --space OPS | docmem index --db ~/kb --prune
docmem ask --db ~/kb "what is our retry budget?"
```

- **API:** the v1 content API, which Data Center, Server and Cloud all serve; read-only GETs, standard library only
  (no new packages). The token is sent only to `DOCMEM_CONFLUENCE_URL` and never written to disk.
  `DOCMEM_CA_BUNDLE` applies here too.
- **Versions:** a page's URI is `<base>/spaces/<KEY>/pages/<id>?version=<n>`. `--prune` with whole spaces removes a
  page's older versions and pages deleted from the space. `--page <id>` scans one page (never pruned around).
- **Text:** the `confluence/1` extractor turns the page's storage format into markdown: headings, paragraphs,
  lists, table rows (cells joined by ` | `), the code and noformat macros as fenced blocks, other macros' bodies.
  Images, attachments, user mentions and macro parameters are dropped.
- **Links:** labels become categories; links to pages become link targets (`<space>:<title>`), so `ask --links`
  follows them as it follows Wikipedia links, and `ask --link-notes` names them.
- **Self-check:** before writing anything, the first page's first passage is read back the way `ask` will read it.
  A site that does not serve page versions as docmem expects stops the scan there, with the reason.
- **Egress policy:** list the Confluence host for `runtime` (`ask` reads it); its role is a free label.
- **Tested** against a stand-in for the API (`tests/test_confluence.py`), not yet against a real Confluence: the
  self-check is what tells you on the first run.

## Any MediaWiki (`scan-mediawiki`)

scan-wiki's trick through a wiki's Action API instead of the Wikipedia dump: for Wikipedia without
dumps.wikimedia.org, and for any other MediaWiki (Fandom, an internal wiki).

```sh
docmem scan-mediawiki --api https://en.wikipedia.org/w/api.php \
    --title "Apollo program" --category "Apollo program missions" --depth 1 | docmem index --db ~/kb
```

- **Selection:** `--title` and `--titles FILE`, `--category` (article pages; `--depth N` levels of subcategories) and
  `--links-of TITLE` (the article pages a page links to). Redirects are followed; a title is scanned once.
- **Revisions:** each page's latest revision is a document named `<script path>/index.php?oldid=<n>`; on English
  Wikipedia that is the URI scan-wiki writes, and both read back the same way. Other wikis are read back through
  the `api.php` beside that `index.php`. The wikitext is extracted locally (`--extractor wikiplain/2`, as scan-wiki),
  never rendered by the server, so the text read back is the text indexed.
- **Links and categories** become link targets and categories, as with scan-wiki: `ask --links` follows links
  between the scanned pages.
- **Private wikis:** `DOCMEM_MEDIAWIKI_API` and a bot password (Special:BotPasswords) in `DOCMEM_MEDIAWIKI_USER` /
  `DOCMEM_MEDIAWIKI_PASSWORD`; the credentials go only to that API.
- **Politeness:** one request at a time, up to 50 pages each, with `maxlag`; HTTP 429 and "server busy" answers
  wait and are retried. Wikimedia asks for a contact in the User-Agent: set `DOCMEM_USER_AGENT`.
- **Self-check:** the first page's first passage is read back before anything is written, as for Confluence.
- **--prune:** the root is the whole wiki, as with scan-wiki: pages of that wiki not in this scan leave the index.
- **Egress policy:** list the wiki's host for `runtime` (`ask` reads revisions from it).

## SysML v2 models (`scan-sysml`)

`docmem scan-sysml` reads a SysML v2 textual model (a `.sysml` file or a directory of them) and writes the same
protocol stream: one `doc` per file, a `section` per named element (the path is `["model", NAME, "package P", ...,
"<kind> <name>"]`), a `passage` per piece of text (header, doc comments, `require constraint`, string values) and a
`link` per reference (`specializes`, `typed_by`, `satisfy` / `satisfy_by`, `allocate`, `connect`, `bind`, `flow`,
`perform`, `exhibit`, `import`, `#` metadata). Links have kind `"model"` and a fragment naming the relation. Nothing
in the model is executed; it is tokenized and parsed.

```sh
docmem scan-sysml ~/models/apollo --model-name apollo11 > apollo.jsonl
docmem index --db ~/kb_model apollo.jsonl          # a model DB of its own
docmem ask --db ~/kb_model --no-answer -k 5 "lunar module descent engine requirements"
```

- **Separate database:** SysML output belongs in a model DB only. Never index it into a prose DB: the two kinds of
  section and link do not mean the same thing.
- **Resolution:** a name is resolved to its qualified name when its first part is declared exactly once in the
  innermost enclosing namespace that declares it (a package or an element). Otherwise the target is the name as
  written. Names imported from other packages are usually written as they are.
- **Text:** a passage's bytes are the text as it appears in the file. Pieces separated only by whitespace form one
  passage, so a header and its doc comment are one; a rationale or a constraint is its own passage.
- **Not modelled:** transitions, successions (`first`, `then`), expressions in calc bodies and similar statements are
  skipped; their leading words are reported on stderr with `file:line` examples.
- **`check_stream`:** the link kind `"model"` is not in `docmem.links.KINDS`, so `tools/check_stream.py` reports every
  link as `bad` until `"model"` is added there. The passage and link offsets themselves check out.
- **KerML:** `.kerml` files are read by the same scanner (`format: "kerml"` on their doc record). Every file of a
  tree is parsed before the command stops, so all parse failures are listed with `file:line`.

### Metamodel, libraries and name resolution

The model DB gets its semantics in three steps. Each writes to the model DB only.

```sh
# 1. the abstract syntax as a concept scheme (SKOS, 177 metaclasses from KerML.kerml, Metaobjects.kerml, SysML.sysml)
python tools/import_sysml_metamodel.py --source SysML-v2-Release --out sysml_metamodel.ttl
docmem ontology load --db $MODEL --skos sysml_metamodel.ttl --scheme sysmlmeta
# 2. the standard libraries as a model of their own, indexed beside the model
docmem scan-sysml SysML-v2-Release/sysml.library --model-name sysml-library > library.jsonl
docmem index --db $MODEL library.jsonl
# 3. resolve every reference (no LLM) and show an element
docmem model-resolve --db $MODEL
docmem model-show --db $MODEL "Apollo11::LunarModule"
```

- **Metamodel:** the release has no `.ecore` or `.uml`. Its abstract syntax is the reflective libraries: each
  `metaclass X specializes Y` in KerML and each `metadata def X specializes Y` in SysML. A supertype that is not a
  metaclass (KerML's `Objects::Object`) is counted and dropped from `broader`. A concept's definition is its doc
  comment, which the release gives to only a few metaclasses, so most use their qualified name.
- **Metaclass of an element:** an edge `element -metaclass-> concept` from the keyword of its declaration. The
  keyword table is `KIND_METACLASS` in `sysml_resolve.py`. Modifiers that change no metaclass are notes
  (`individual part def` is a `PartDefinition` with note `individual`). A keyword that is not in the table is
  unmapped and listed in the report, with no edge. A bare `in x : T` (no keyword) is a `Feature`.
- **Resolved edges** between sections: `r_typed_by`, `r_specializes`, `r_subsets`, `r_redefines`, `r_satisfy`
  (satisfier to requirement, from `satisfy X by Y`, or the owner when there is no `by`), `r_allocate` (`allocate A to
  B`: A to B) and `r_perform`. Each carries `as_written`, `file` and `line`. Re-running replaces them. A graph keeps one
  edge per (source, target, relationship name), so each written statement gets its own relationship name,
  `r_satisfy@FILE:LINE#N` (`relation_id`): two identical `satisfy` lines are two edges, and the export emits both.
- **Resolution rules** (`docmem/sysml_resolve.py`): a head name is looked up in the enclosing namespaces, innermost
  first; in each: owned members, then inherited members (supertypes and typings, breadth first, so the most specific
  wins), then imports. `import X::*` brings in the public members of X, `import X::**` also those of the namespaces X
  owns, `import X::Y` just Y. An import is private unless `public import` is written, and only public imports are
  re-exported. A segment after `::` is looked up among the members of the namespace before it.
- **Implicit supertypes:** a definition or usage with no declared supertype takes the library base of its keyword
  (`part` → `Parts::Part`, `connection` → `Connections::Connection`, and so on: `DEFAULT_SUPERTYPE`), and every type
  has `Base::Anything` as its least specific supertype (KerML). `model-show` lists only the declared types: implicit
  ones are not edges.
- **Unnamed redefinitions:** a usage with no name of its own that redefines a feature (`part :>> crew { ... }`,
  `attribute :>> powerLoad = 450 [W];`, `ref :>> y;`, `:>> x;`, KerML `feature redefines x`) is named after that feature,
  as in SysML v2. Its section label is its kind and that name (`part crew`, `ref redefinition y`), and its stream record
  carries `"unnamed_redefinition": true` (the DB keeps no such flag). It is the source of its `r_redefines` edge, and
  its body is a scope for its children (`...::crew::spaceSuits`).
- **Anonymous usages:** an unnamed usage with a body and no redefinition (`part : T { part x; }`) is a scope for the
  names in its body, through its own typings. It has no section, so a reference inside it resolves but writes no edge
  (status `anonymous`). Its body's qualified names carry a `<anon OFFSET>` segment. A bare `part : T;` has neither a
  section nor a scope, and its links belong to the enclosing element. Unnamed specializations (`part :> x`) are not
  renamed.
- **Aliases:** `alias X for Y;` is an element of kind `alias`; a lookup that finds it continues at Y. Short names
  (`<'FLR-R001'> Name`) are second keys of their element.
- **What is approximated:** redefinition is matched by name, not by feature identity, and a feature with the same name
  in two supertypes at the same depth is the first one written. Feature chains (`a.b.c`) look each segment up as a member
  of the namespace before it, not of the feature's type, so `that.edges` is unresolved. A name that matches two elements
  is ambiguous and stays unresolved, not guessed: `MagneticDipoleMomentUnit` in `SI.sysml` is one such case (two
  definitions public-imported into `ISQ`). Import visibility defaults to private, as in KerML; the resolver assumes it.
  Nested `import X::**` is followed through owned namespaces only. Qualified names are the scanner's, without the model
  name: two models that declare one top-level package name share it. `subject`, `actor` and `stakeholder` have no usage
  metaclass in the reflective model, so they are unmapped. `model-resolve` re-parses the source files because the graph
  keeps no link offsets and no visibility; every parsed element must match a stored section (or the command stops), so
  a stale index is caught rather than read.
- **Not resolved:** successions and `end x [1] feature y` with a multiplicity before the keyword (`y` is not declared),
  and KerML's implicit `that` and `self` where the scope does not reach `Base::Anything` (`subsets that`).
- **`model-show`** reads only the graph: the metaclass and its ancestors in the metamodel, the owner, the types up to
  the library roots, the owned features, and the inherited features (from every type, transitively, each name once,
  from the most specific type, with redefinitions applied).

### Export to nomograph-sysml and sysmldiag

The resolved model can be read by nomograph-sysml and by sysledge's sysmldiag, in nomograph's index format.

```sh
docmem model-export --db $MODEL --model apollo11 --out apollo_index.json      # add --include-library for all of it
nomograph-sysml stat --index apollo_index.json
PYTHONPATH=tools python3 -m sysmldiag --index apollo_index.json --out reports/diagrams --views all --format mermaid
docmem model-check --db $MODEL --model apollo11                               # nomograph's checks, stored as findings
docmem model-gaps  --db $MODEL --check UnverifiedRequirements --under TechnicalRequirementsPackage
```

- **Targets** are the resolved qualified names (`r_typed_by`, `r_specializes`, `r_subsets` as `Specialize`,
  `r_redefines`, `r_satisfy`, `r_perform`, `r_allocate`). Member comes from each element's owner, and an element's
  `doc` from its own doc comment, read back from the file.
- **Library elements** are exported where a model element refers to them, with their owners. `--include-library`
  exports all of them. A SysML keyword not in `KEYWORD_KIND` is exported as `generic_usage` and listed in the report.
- **Not exported:** imports, `bind`, `connect`, `exhibit` and transitions (the DB keeps none of them as resolved edges),
  and the `#refinement` statements that nomograph lists as elements. A relationship's span is its whole line, since the
  DB keeps lines but no columns.
- **Model checks** run nomograph's `check all --detail` on the export. Each finding is a `ModelFinding` node with an
  `about` edge to its element's section. A re-run replaces them. `model-gaps` lists them.

## Decision models (Microsoft Decision-1 / Kev)

`docmem/decide.py` is a small client for System One-style decision models: one request per state, with many
questions (yes/no probability, a choice distribution, or a score). Answers are cached in a JSONL file, keyed by a hash
of model, state and question; the state text is never written.

```sh
export DOCMEM_DECIDER_URL=https://your-resource.cognitiveservices.azure.com   # or http://localhost:8080 for Kev
export DOCMEM_DECIDER_KEY=...           # the api-key (Kev: optional, sent as "local")
export DOCMEM_DECIDER_MODEL=your-deployment                                   # or the Kev model
docmem decide-check                     # one request: prints the parsed answer and the raw JSON
```

- **Flavor:** `DOCMEM_DECIDER_FLAVOR=foundry|kev`; by default `foundry` when the URL names Azure, else `kev`.
- **Entra:** `DOCMEM_DECIDER_AUTH=entra` (foundry) sends a token from `azure-identity` (`pip install azure-identity`).
- **Flags:** `docmem decide-check --url --key --model --flavor --auth --type noul|choice|score`; a flag overrides its variable.
- **Foundry field names are not documented.** The parser tries `probability`, `noul`, `p`, `value` for a yes/no
  probability, `probabilities` or `distribution` for a choice, `score` or `mean` for a score, and says on stderr which
  fields the first answer had. Run `decide-check` once and pin the names in `decide.py` if they differ.
- **Python:** `Decider.from_env(cache=Path("kb/decider_cache.jsonl")).decide(state, {"safe": {"type": "noul", "instructions": "Is it safe?"}})`
  returns `{name: Decision}` with `p_yes`, `probabilities`, `score`, `choice`, `confidence` and `raw`.

## The store

Since 0.2 docmem writes its own store, `docmem/kb.py`, instead of going through cognee and its Ladybug graph. It keeps
the part of cognee's model docmem used, and nothing else:

- **Tables**, Lance format, written by nanolance under `<db>/store/`: `graph_nodes` (id, type, name, properties as JSON),
  `graph_edges` (source, relationship, target, properties) and one vector table per index field, `<Type>_<field>`, of
  ids and vectors only. The keyword index stays where it was, under `<db>/system/databases/`.
- **DataPoint**: a node's id derives from its `identity_fields`; a field holding another node (or a list of them) is
  an edge named after the field; each `index_fields` field is embedded; a `Field(exclude=True)` field is embedded but
  never stored. Vector rows never hold text, so passage text is in no table (`tools/check_no_text.py`).
- **Embeddings** as cognee made them: fastembed locally or an OpenAI-compatible server; an empty text gets a zero
  vector, and a text longer than the local model takes at once is embedded as two overlapping halves, averaged,
  rather than cut off.
- **No Cypher.** The graph patterns docmem matched (one or two hops by relationship name, node ids and node types) are
  `KB.edges()` calls.
- **Writes** hold a file lock in `<db>/store/`; reads take none. Single user.

An index built by docmem 0.1 (cognee) is refused with a message: index into a new `--db`.

`tools/parity.py` runs two docmem installations over one corpus (index, re-index, retrieval, then an edit with
`--prune`) and reports where they differ. Against 0.1 on this repository's `docs/`: the same nodes, the same update
counts after the edit, and the same top-10 passages and distances for all 24 questions, before and after.

## Alignment with a model DB

`docmem align` links model elements (SysML sections) to prose documents, with no LLM, into a separate directory:

```sh
docmem align --kb KBDB --model MODELDB --model-name apollo11 --out ALIGNDIR
docmem ask --db KBDB --with-model ALIGNDIR --model-db MODELDB "question"   # prose questions, plus model items
docmem ask --db MODELDB --with-prose ALIGNDIR --prose-db KBDB "question"   # model questions, plus prose items
```

- **Direct:** each element is scored against each document (name, keyword, vector); the top documents above the threshold are kept.
- **Propagation** (`--no-propagate` turns it off): an element with no direct row inherits the documents of its model
  relations: a requirement takes its satisfier's (`satisfied by`), a usage or specialization takes its definition's
  (`typed by`, `specializes`), a requirement definition takes its usages' (`usage of`), and an element takes its owner's
  (`owned by`). Each link multiplies the score by 0.8, at most two links, three documents per element. A row records
  its `basis` (`direct` or `propagated`), the `origin` element and the `path` of relations it came along.
- **Query search:** with `--with-model` / `--with-prose`, the question is also searched in the other DB (model elements
  by their centroid, prose passages by their vectors); `--aligned N` items each. Items are marked `found_by`:
  `alignment` (stored rows), `query`, or `alignment+query`. `--no-query-align` keeps only the stored alignment.
- **Coverage:** `meta.json` and the `align` output count elements aligned directly and with propagation, per kind.

### From the model's own provenance (`align --from-provenance`)

A model that cites its sources (`@Provenance { source = "repo@commit:path#anchor"; }`) states its alignment itself, so
no scoring is needed:

```sh
docmem scan ~/repo --ext .h,.cpp,.yml,.cmake --name CMakeLists.txt --include-hidden | docmem index --db ~/kb
docmem align --from-provenance --kb ~/kb --model ~/model_db --model-name NAME --corpus ~/repo --repo repo@commit --out ALIGNDIR
```

- **Owner:** an annotation belongs to the innermost model element whose declaration holds it.
- **Anchor:** a markdown heading slug (`#scope--non-goals`) names that section's passages (`heading`); a code symbol
  names the passages where it is declared (`definition`) or, failing that, mentioned (`mention`); no anchor names the
  whole file (`file`); an anchor found nowhere gives the whole document at a lower score (`anchor-unmatched`).
- **Rows:** signal `provenance`, one row per element and document, as `align` writes them, so `ask --with-model` reads
  them unchanged. `meta.json` counts the annotations, the anchor forms and the sources whose file is not in the KB.
- **Code and text files** (`scan --ext`, `--name`) are cut with no heading detection, so a `#` comment in CMake or YAML
  is not a section; their passage path is the file name. `--include-hidden` reads hidden directories such as `.github`.
