"""Prepare labelled corpora for the temporal-hints benchmark (SDK-961).

Downloads each corpus, reads its documents with their hand-labelled dates, and
writes them to ``data/documents.jsonl``, one document per line.
"""

import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree

DATA_DIR = Path(__file__).parent / "data"
# Zip archives from the mirror that the `tieval` package downloads from, with each
# corpus's language (each corpus is in one language, so none is detected here).
CORPORA = {
    "wikiwars": ("https://drive.inesctec.pt/s/8ZPnNPfofwyyLT9/download", "en"),
    "platinum": ("https://drive.inesctec.pt/s/jpj3iwBDqiW2rWM/download", "en"),
    "timebank": ("https://drive.inesctec.pt/s/ndNDjnKq9CTdR8Q/download", "en"),
    "aquaint": ("https://drive.inesctec.pt/s/EsCsL6bayxsg5Co/download", "en"),
    "tcr": ("https://drive.inesctec.pt/s/WCFxDPc9JeQxG3e/download", "en"),
    "meantime_english": ("https://drive.inesctec.pt/s/jbHfZYpb3Y3Cs5T/download", "en"),
    "ancient_time_english": ("https://drive.inesctec.pt/s/FjHtY3wBYPwciSL/download", "en"),
    "wikiwars_de": ("https://drive.inesctec.pt/s/ysw4DGrpX9RT6ec/download", "de"),
    "meantime_spanish": ("https://drive.inesctec.pt/s/HE7qxH6BP6nPEkg/download", "es"),
    "meantime_italian": ("https://drive.inesctec.pt/s/m4jckQLrYSxmTEq/download", "it"),
    "meantime_dutch": ("https://drive.inesctec.pt/s/pQA3RcKiko2GcMX/download", "nl"),
}
# Unlabelled English texts from the ticket's sanity set. The two novels state no calendar
# date, so any Timestamp in them is wrong (item 3: words taken for months); the other two
# hold quantities that look like years (item 5: "2300 feet", "1000 MW").
GUTENBERG = "https://www.gutenberg.org/cache/epub/{0}/pg{0}.txt"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles={}"
SANITY_TEXTS = {
    "alice": GUTENBERG.format(11),
    "great_expectations": GUTENBERG.format(1400),
    "voyage_of_the_beagle": GUTENBERG.format(944),
    "chernobyl_disaster": WIKIPEDIA.format("Chernobyl_disaster"),
}


def main() -> None:
    documents = []
    for corpus, (url, language) in CORPORA.items():
        corpus_dir = download_corpus(corpus, url)
        documents += [read_document(corpus, language, path) for path in document_files(corpus_dir)]
    write_documents(documents, DATA_DIR / "documents.jsonl")
    sanity = [sanity_document(name, url) for name, url in SANITY_TEXTS.items()]
    write_documents(sanity, DATA_DIR / "sanity.jsonl")


def download_corpus(corpus: str, url: str) -> Path:
    """Download and unzip a corpus into data/raw/, unless it is already there."""
    raw_dir = DATA_DIR / "raw"
    if not (raw_dir / corpus).is_dir():
        with urllib.request.urlopen(url) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(raw_dir)
    return raw_dir / corpus


def sanity_document(name: str, url: str) -> dict:
    """One unlabelled text of the sanity set, shaped like a labelled document."""
    text = sanity_text(download_text(name, url))
    return {"corpus": "sanity", "language": "en", "name": name, "text": text, "dates": []}


def download_text(name: str, url: str) -> str:
    """Download a text into data/raw/sanity/, unless it is already there."""
    path = DATA_DIR / "raw" / "sanity" / name
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "temporal-hints-eval"})
        with urllib.request.urlopen(request) as response:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8")


def sanity_text(raw: str) -> str:
    """The body of a downloaded text: a Wikipedia extract, or a Gutenberg book without
    its license header and footer (they hold release dates)."""
    if raw.startswith("{"):
        (page,) = json.loads(raw)["query"]["pages"].values()
        return page["extract"]
    body = re.search(r"\*\*\* START OF .*?\*\*\*(.*)\*\*\* END OF ", raw, re.DOTALL)
    return body.group(1).replace("\r\n", "\n").strip()


def document_files(corpus_dir: Path) -> list[Path]:
    """The corpus's annotated documents: TimeML (.tml), TIMEX2 key files (.key.xml) or
    MEANTIME files (.xml)."""
    return sorted([*corpus_dir.rglob("*.tml"), *corpus_dir.rglob("*.xml")])


def read_document(corpus: str, language: str, path: Path) -> dict:
    """One document: its plain body text and the labelled dates inside it."""
    root = ElementTree.parse(path).getroot()
    if root.tag == "Document":
        text, dates = meantime_body(root)
    else:
        text, dates = flatten(root.find(".//TEXT"))
    # Only the extension goes: names like APW19980213.1310 are unique only in full.
    name = path.name.removesuffix(".key.xml").removesuffix(".tml").removesuffix(".xml")
    return {"corpus": corpus, "language": language, "name": name, "text": text, "dates": dates}


def meantime_body(root: ElementTree.Element) -> tuple[str, list[dict]]:
    """A MEANTIME file's text (its ``raw`` element) and dates (offsets into that text)."""
    dates = [
        labelled_date(node, *map(int, node.get("offsets").split()))
        for node in root.iter("TIMEX3")
        if node.get("offsets")
    ]
    return root.find("raw").text or "", dates


def flatten(element: ElementTree.Element) -> tuple[str, list[dict]]:
    """Strip the tags inside ``element``, recording where each date tag's text lands."""
    parts: list[str] = []
    dates: list[dict] = []

    def walk(node: ElementTree.Element) -> None:
        start = sum(len(part) for part in parts)
        parts.append(node.text or "")
        for child in node:
            walk(child)
            parts.append(child.tail or "")
        if node.tag in ("TIMEX2", "TIMEX3"):
            dates.append(labelled_date(node, start, sum(len(part) for part in parts)))

    walk(element)
    return "".join(parts), dates


def labelled_date(node: ElementTree.Element, start: int, end: int) -> dict:
    """A date tag's span, value and type; TIMEX2 has no type, so it is derived from val."""
    if node.tag == "TIMEX3":
        value, kind = node.get("value", ""), node.get("type", "")
    else:
        value = node.get("val", "")
        kind = timex2_type(value, node.get("set") == "YES")
    return {"start": start, "end": end, "value": value, "type": kind}


def timex2_type(value: str, is_set: bool) -> str:
    """The TIMEX3 type a TIMEX2 value corresponds to (the rule SDK-961 scored with)."""
    if value.startswith("P"):
        return "DURATION"
    if is_set:
        return "SET"
    return "TIME" if re.search(r"T\d", value) else "DATE"


def write_documents(documents: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
