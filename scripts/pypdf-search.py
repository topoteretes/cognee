#!/Users/johncastano/Documents/GIT-HOME/OPENSRC/cognee/.venv/bin/python
import pathlib
import sys

import pypdf

root = pathlib.Path(sys.argv[1])
for p in sorted(root.rglob("*.pdf")):
    try:
        r = pypdf.PdfReader(str(p))
        if sum(len((pg.extract_text() or "").strip()) for pg in r.pages[:3]) == 0:
            print("NO-TEXT", p)
    except Exception as e:  # noqa: BLE001 - report every bad PDF and keep scanning
        print("BAD", p, type(e).__name__, e)
print("done")
