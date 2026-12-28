"""
Multi-format Document Parser.

Delegates document parsing to specialized parsers based on file extension:
- PDF (.pdf) → PyMuPDFParser
- Word (.docx, .doc) → DocxParser
"""

import logging
from pathlib import Path

from app.core.interfaces import DocumentParser, ParsedDocument
from app.services.parsing.pdf_parser import PyMuPDFParser
from app.services.parsing.docx_parser import DocxParser

logger = logging.getLogger(__name__)


class MultiFormatParser(DocumentParser):
    """Composite parser that routes files to PDF or DOCX parsers."""

    def __init__(self):
        self._pdf_parser = PyMuPDFParser()
        self._docx_parser = DocxParser()
        self._supported_exts = (
            set(self._pdf_parser.supported_extensions()) |
            set(self._docx_parser.supported_extensions())
        )

    def parse(self, file_path: str) -> ParsedDocument:
        """Parse document using the appropriate format parser."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext in self._docx_parser.supported_extensions():
            return self._docx_parser.parse(file_path)
        elif ext in self._pdf_parser.supported_extensions():
            return self._pdf_parser.parse(file_path)
        else:
            raise ValueError(f"Unsupported file format: '{ext}'. Supported: {sorted(self._supported_exts)}")

    def supported_extensions(self) -> list[str]:
        return sorted(self._supported_exts)
