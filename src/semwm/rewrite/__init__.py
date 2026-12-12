"""Watermark existing documents with SemStamp by grounded rewriting, and verify them."""

from .chain import chain_from_text, chain_sentences, is_scorable
from .document_io import Block, SourceDocument, read_document, write_docx

__all__ = ["Block", "SourceDocument", "chain_from_text", "chain_sentences", "is_scorable", "read_document",
           "write_docx"]
