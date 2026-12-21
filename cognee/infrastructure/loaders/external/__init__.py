"""
External loader implementations for cognee.

This module contains loaders that depend on external libraries:
- pypdf_loader: PDF processing using pypdf
- docling_loader: Office, OpenDocument, HTML, e-mail and EPUB files using docling
- advanced_pdf_loader: Layout-aware PDF extraction using docling's models
- dlt_loader: Data lake/warehouse integration using DLT

These loaders are optional and only available if their dependencies are installed.
"""

from .pypdf_loader import PyPdfLoader

__all__ = ["PyPdfLoader"]

# Conditional imports based on dependency availability
try:
    from .advanced_pdf_loader import AdvancedPdfLoader

    __all__.append("AdvancedPdfLoader")
except ImportError:
    pass

try:
    from .beautiful_soup_loader import BeautifulSoupLoader

    __all__.append("BeautifulSoupLoader")
except ImportError:
    pass

try:
    from .docling_loader import DoclingLoader

    __all__.append("DoclingLoader")
except ImportError:
    pass

try:
    from .dlt_csv_loader import DltCsvLoader

    __all__.append("DltCsvLoader")
except ImportError:
    pass
