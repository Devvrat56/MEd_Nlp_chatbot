"""
Text Cleaner Module
===================
Cleans raw extracted PDF text for knowledge base ingestion.
Handles: page numbers, headers/footers, blank pages, encoding issues,
hyphenated words, table of contents entries, and noise removal.
"""

import re
import unicodedata


class TextCleaner:
    """Cleans raw text extracted from PDF pages."""

    # Common footer/header patterns to remove (standalone lines)
    # These use ^ and $ to avoid stripping legimate text within paragraphs
    NOISE_PATTERNS = [
        # Page numbers (standalone digits, possibly with surrounding whitespace)
        r'^\s*\d{1,4}\s*$',
        # Page numbers at start/end of text like "12\n" or "\n45"
        r'^\d{1,3}\n',
        r'\n\d{1,3}$',
        # Common header/footer markers
        r'^\s*page\s+\d+\s*(of\s+\d+)?\s*$',
        r'^\s*©\s*\d{4}.*$',  # Copyright lines
        # Institutional noise (seen in samples)
        r'^\s*Breast\s+Oncology\s+Nurse\s+Navigators\s*$',
        r'^\s*Mount\s+Carmel\s+Health\s+System\s*$',
        r'^\s*Mount\s+Carmel\s*$',
        r'^\s*A\s+Journey\s+Through\s+Your\s+Care\s*$',
        r'^\s*Breast\s+Cancer\s+Guide\s*$',
        r'^\s*THE\s+MOUNT\s+CARMEL\s+BREAST\s+ONCOLOGY\s+NURSE\s+NAVIGATORS\s*$',
        # Repeated underscores/dashes/dots
        r'^[_\-=]{5,}$',
        r'^[.\s]{10,}$',
    ]

    # Lines that indicate blank/filler pages
    SKIP_INDICATORS = [
        'notes',
        'this page intentionally left blank',
        'this page is intentionally left blank',
        'blank page',
    ]

    # Medical term standardization mapping
    MEDICAL_TERM_MAP = {
        r'\bHER2\s*/\s*neu\b': 'HER2/neu',
        r'\bER\s*/\s*PR\b': 'ER/PR',
        r'\bOncotype\s+DX\b': 'Oncotype DX',
        r'\bNon-Small\s+Cell\b': 'Non-Small Cell',
        r'\bAdjuvant\s+Systemic\s+Therapy\b': 'adjuvant systemic therapy',
    }

    def __init__(self):
        self.compiled_noise = [
            re.compile(p, re.IGNORECASE | re.MULTILINE)
            for p in self.NOISE_PATTERNS
        ]
        self.medical_patterns = [
            (re.compile(p, re.IGNORECASE), repl)
            for p, repl in self.MEDICAL_TERM_MAP.items()
        ]

    def clean_text(self, text: str) -> str:
        """
        Full cleaning pipeline for a single text block.
        """
        if not text or not text.strip():
            return ""

        text = self._fix_encoding(text)
        text = self._clean_toc_entries(text)
        text = self._remove_noise_lines(text)
        text = self._fix_hyphenation(text)
        text = self._join_broken_sentences(text)
        text = self._normalize_medical_terms(text)
        text = self._normalize_whitespace(text)
        text = self._remove_excessive_newlines(text)

        return text.strip()

    def is_blank_page(self, text: str) -> bool:
        """
        Check if a page is essentially blank or just filler.
        """
        if not text:
            return True

        cleaned = text.strip().lower()

        # Very short text (less than 30 chars) is likely just a page number
        if len(cleaned) < 30:
            return True

        # Check for filler page indicators
        for indicator in self.SKIP_INDICATORS:
            if indicator in cleaned and len(cleaned) < 200:
                return True

        # Pages that are mostly underscores/dashes (blank note pages)
        non_filler = re.sub(r'[_\-\s\n]', '', cleaned)
        if len(non_filler) < 20 and len(cleaned) > 50:
            return True

        return False

    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues and replace specific PDF symbols."""
        # Normalize unicode characters
        text = unicodedata.normalize('NFKD', text)

        # Fix common encoding artifacts and specific symbols
        replacements = {
            '\u2019': "'",      # Right single quotation mark
            '\u2018': "'",      # Left single quotation mark
            '\u201c': '"',      # Left double quotation mark
            '\u201d': '"',      # Right double quotation mark
            '\u2013': '-',      # En dash
            '\u2014': '-',      # Em dash
            '\u2026': '...',    # Ellipsis
            '\u00a0': ' ',      # Non-breaking space
            '\u2248': '- ',     # ALMOST EQUAL TO () used as bullet
            '\uf0bb': '- ',     # Private use bullet
            '\u2022': '- ',     # Bullet point
            '\u00b7': '- ',     # Middle dot
            '\uf0b7': '- ',     # Private use bullet
            '\uf0a7': '- ',     # Private use bullet
            '\t': ' ',          # Tab to space
            '\r\n': '\n',       # Windows line ending
            '\r': '\n',         # Old Mac line ending
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        # Remove any remaining control characters except newline
        text = ''.join(
            char for char in text
            if char == '\n' or not unicodedata.category(char).startswith('C')
        )

        return text

    def _clean_toc_entries(self, text: str) -> str:
        """Remove Table of Contents style lines like 'Topic........4'."""
        # Matches lines with text, followed by many dots, followed by a number
        # Updated to account for leading/trailing whitespace
        text = re.sub(r'^\s*[A-Za-z\s,/()\-&?]+\s*\.{3,}\s*\d+\s*$', '', text, flags=re.MULTILINE)
        return text

    def _remove_noise_lines(self, text: str) -> str:
        """Remove noisy lines like standalone page numbers."""
        lines = text.split('\n')
        cleaned_lines = []

        for line in lines:
            stripped = line.strip()

            if not stripped:
                cleaned_lines.append('')
                continue

            # Check against noise patterns
            is_noise = False
            for pattern in self.compiled_noise:
                if pattern.fullmatch(stripped): # Use fullmatch because we already stripped
                    is_noise = True
                    break

            if not is_noise:
                cleaned_lines.append(line)

        return '\n'.join(cleaned_lines)

    def _fix_hyphenation(self, text: str) -> str:
        """Fix words that were hyphenated across line breaks."""
        text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
        return text

    def _join_broken_sentences(self, text: str) -> str:
        """Join lines that seem to be parts of the same sentence."""
        lines = text.split('\n')
        if not lines:
            return text

        joined_lines = []
        for i in range(len(lines)):
            line = lines[i].strip()
            if not line:
                joined_lines.append('')
                continue

            if not joined_lines or not joined_lines[-1].strip():
                joined_lines.append(line)
                continue

            last_line = joined_lines[-1].strip()
            
            # Heuristic for joining:
            should_join = False
            if last_line and last_line[-1] not in '.!?:;':
                if line and line[0].islower():
                    should_join = True
                elif re.search(r'\b(and|or|with|the|of|in|to|for|a|an|is|are)\s*$', last_line, re.IGNORECASE):
                    should_join = True
            
            if should_join:
                joined_lines[-1] = joined_lines[-1].rstrip() + " " + line
            else:
                joined_lines.append(line)

        return '\n'.join(joined_lines)

    def _normalize_medical_terms(self, text: str) -> str:
        """Standardize medical term formatting."""
        for pattern, repl in self.medical_patterns:
            text = pattern.sub(repl, text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace within lines."""
        lines = text.split('\n')
        normalized = []

        for line in lines:
            line = re.sub(r'[ \t]+', ' ', line)
            normalized.append(line.strip())

        return '\n'.join(normalized)

    def _remove_excessive_newlines(self, text: str) -> str:
        """Replace excessive newlines (3+) with double newline."""
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text

    def clean_document_pages(self, pages: list) -> list:
        """Clean all pages of a document."""
        cleaned_pages = []

        for page in pages:
            text = page.get('text', '')

            if self.is_blank_page(text):
                continue

            cleaned_text = self.clean_text(text)

            if cleaned_text and len(cleaned_text.split()) >= 10:
                cleaned_pages.append({
                    'page': page.get('page', 0),
                    'text': cleaned_text,
                    'type': page.get('type', 'text'),
                    'word_count': len(cleaned_text.split())
                })

        return cleaned_pages


def clean_text(text: str) -> str:
    """Convenience function for cleaning a single text block."""
    cleaner = TextCleaner()
    return cleaner.clean_text(text)
