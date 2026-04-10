"""
Smart Chunker Module
====================
Splits cleaned text into intelligent, overlapping chunks suitable
for a chatbot knowledge base. Uses heading detection, semantic
boundaries, and topic-based enrichment for high-detail medical content.
"""

import re
from typing import Optional, List, Dict, Set


class SmartChunker:
    """
    Splits document text into semantically meaningful chunks with overlap.
    Enriches chunks with topic-based metadata (Surgery, Stage, Therapy).
    """

    # Patterns that indicate a section heading
    HEADING_PATTERNS = [
        # ALL CAPS lines (at least 3 words, max 80 chars)
        re.compile(r'^[A-Z][A-Z\s,\-&/()]{5,80}$', re.MULTILINE),
        # Title Case lines that are short (likely headings)
        re.compile(r'^(?:[A-Z][a-z]+\s*){2,8}$', re.MULTILINE),
        # Lines ending with colon (topic: style)
        re.compile(r'^[A-Z][A-Za-z\s,\-]{5,60}:\s*$', re.MULTILINE),
        # Numbered sections like "1. Introduction" or "Chapter 1"
        re.compile(r'^(?:Chapter|Section|Part)?\s*\d+[\.\)]\s*[A-Z].*$', re.MULTILINE),
    ]

    # Topic-specific keyword mappings
    TOPIC_KEYWORDS = {
        'surgery': {
            'surgery', 'surgical', 'mastectomy', 'resection', 'lumpectomy', 
            'biopsy', 'procedure', 'incision', 'operating', 'post-op', 'pre-op',
            'reconstruction', 'lymph node dissection'
        },
        'staging': {
            'stage', 'staging', 'tnm', 'metastasis', 'metastatic', 'grade', 
            'classification', 'spread', 'in situ', 'localized', 'regional', 
            'distant', 't0', 't1', 't2', 't3', 't4', 'n0', 'n1', 'n2', 'n3', 'm0', 'm1'
        },
        'therapy': {
            'therapy', 'treatment', 'chemotherapy', 'radiation', 'radiotherapy',
            'adjuvant', 'neoadjuvant', 'systemic', 'immunotherapy', 'hormone', 
            'targeted', 'infusion', 'dosage', 'regimen', 'toxicity', 'side effects'
        }
    }

    def __init__(
        self,
        target_chunk_size: int = 700,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1200,
        overlap_size: int = 100
    ):
        """
        Args:
            target_chunk_size: Ideal number of words per chunk
            min_chunk_size: Minimum words for a valid chunk
            max_chunk_size: Maximum words before forced split
            overlap_size: Number of words to overlap between chunks
        """
        self.target_chunk_size = target_chunk_size
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size

    def chunk_document(
        self,
        pages: List[Dict],
        source_file: str,
        category: str
    ) -> List[Dict]:
        """
        Chunk an entire document into knowledge base entries.
        """
        if not pages:
            return []

        # Combine all pages into sections with page tracking
        sections = self._detect_sections(pages)

        # Create chunks from sections
        chunks = []
        chunk_counter = 0

        for section in sections:
            # Topic detection based on section title
            section_topics = self._detect_topics(section['title'])

            section_chunks = self._split_section(
                text=section['text'],
                section_title=section['title'],
                page_range=section['page_range']
            )

            for chunk_text, chunk_pages in section_chunks:
                word_count = len(chunk_text.split())

                if word_count < self.min_chunk_size:
                    continue

                # Final topic detection based on chunk text combined with section title
                chunk_topics = self._detect_topics(chunk_text, section_topics)
                keywords = self._extract_keywords(chunk_text, chunk_topics)

                chunk_counter += 1
                chunk_id = f"{category}_{chunk_counter:05d}"

                chunks.append({
                    'chunk_id': chunk_id,
                    'text': chunk_text,
                    'source_file': source_file,
                    'category': category,
                    'topics': list(chunk_topics),
                    'keywords': keywords,
                    'page_range': chunk_pages,
                    'section_title': section['title'],
                    'word_count': word_count,
                    'char_count': len(chunk_text)
                })

        return chunks

    def _detect_sections(self, pages: List[Dict]) -> List[Dict]:
        """
        Detect section boundaries from page texts.
        """
        full_text = ""
        page_positions = []

        for page in pages:
            page_positions.append((len(full_text), page['page']))
            full_text += page['text'] + "\n\n"

        headings = self._find_headings(full_text)

        if not headings:
            page_nums = [p['page'] for p in pages]
            return [{
                'title': 'General Content',
                'text': full_text.strip(),
                'page_range': [min(page_nums), max(page_nums)]
            }]

        sections = []

        for i, (pos, heading) in enumerate(headings):
            start = pos
            end = headings[i + 1][0] if i + 1 < len(headings) else len(full_text)

            section_text = full_text[start:end].strip()

            if section_text.startswith(heading):
                section_text = section_text[len(heading):].strip()

            if not section_text:
                continue

            section_pages = self._get_page_range(
                start, end, page_positions
            )

            sections.append({
                'title': heading.strip(),
                'text': section_text,
                'page_range': section_pages
            })

        if headings and headings[0][0] > 0:
            pre_text = full_text[:headings[0][0]].strip()
            if pre_text and len(pre_text.split()) >= self.min_chunk_size:
                pre_pages = self._get_page_range(
                    0, headings[0][0], page_positions
                )
                sections.insert(0, {
                    'title': 'Introduction',
                    'text': pre_text,
                    'page_range': pre_pages
                })

        return sections if sections else [{
            'title': 'General Content',
            'text': full_text.strip(),
            'page_range': [pages[0]['page'], pages[-1]['page']]
        }]

    def _find_headings(self, text: str) -> List[tuple]:
        """
        Find section headings in the text.
        """
        headings = []
        seen_positions = set()

        for pattern in self.HEADING_PATTERNS:
            for match in pattern.finditer(text):
                heading_text = match.group().strip()
                pos = match.start()

                if len(heading_text) < 5:
                    continue

                if re.match(r'^[\d\s.]+$', heading_text):
                    continue

                too_close = False
                for seen_pos in seen_positions:
                    if abs(pos - seen_pos) < 5:
                        too_close = True
                        break

                if not too_close:
                    headings.append((pos, heading_text))
                    seen_positions.add(pos)

        headings.sort(key=lambda x: x[0])
        return headings

    def _detect_topics(self, text: str, initial_topics: Set[str] = None) -> Set[str]:
        """
        Identify medical topics in the given text.
        """
        topics = initial_topics.copy() if initial_topics else set()
        text_lower = text.lower()

        for topic, keywords in self.TOPIC_KEYWORDS.items():
            # Check for multiple keywords to confirm topic relevance
            match_count = sum(1 for kw in keywords if kw in text_lower)
            
            # If a topic header is present or 2+ keywords are in the text
            if any(topic in text_lower for topic in [topic, topic.capitalize()]):
                if match_count >= 1:
                    topics.add(topic)
            elif match_count >= 2:
                topics.add(topic)

        return topics

    def _extract_keywords(self, text: str, topics: Set[str]) -> List[str]:
        """
        Extract specific medical keywords from the text based on detected topics.
        """
        extracted = set()
        text_lower = text.lower()

        for topic in topics:
            if topic in self.TOPIC_KEYWORDS:
                for kw in self.TOPIC_KEYWORDS[topic]:
                    if kw in text_lower:
                        extracted.add(kw)
        
        # Sort for consistency and return top 15
        return sorted(list(extracted))[:15]

    def _split_section(
        self,
        text: str,
        section_title: str,
        page_range: list
    ) -> List[tuple]:
        """
        Split a section into chunks. Topics like Surgery or Staging 
        get slightly larger max sizes to preserve context.
        """
        # Dynamic size based on importance
        is_critical = any(kw in section_title.lower() for kw in ['surgery', 'stage', 'stagi', 'therapy', 'treat'])
        current_max = self.max_chunk_size * 1.2 if is_critical else self.max_chunk_size
        
        words = text.split()
        total_words = len(words)

        if total_words <= current_max:
            return [(text, page_range)]

        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        chunks = []
        current_chunk_words = []
        current_word_count = 0

        for para in paragraphs:
            para_words = para.split()
            para_word_count = len(para_words)

            if (current_word_count + para_word_count > current_max
                    and current_word_count >= self.min_chunk_size):

                chunk_text = ' '.join(current_chunk_words)
                chunks.append((chunk_text, page_range))

                overlap = current_chunk_words[-self.overlap_size:] \
                    if len(current_chunk_words) > self.overlap_size else []
                current_chunk_words = overlap + para_words
                current_word_count = len(current_chunk_words)

            else:
                current_chunk_words.extend(para_words)
                current_word_count += para_word_count

        if current_chunk_words and current_word_count >= self.min_chunk_size:
            chunk_text = ' '.join(current_chunk_words)
            chunks.append((chunk_text, page_range))
        elif current_chunk_words and chunks:
            last_text, last_pages = chunks[-1]
            merged = last_text + ' ' + ' '.join(current_chunk_words)
            chunks[-1] = (merged, page_range)

        # Handle force splits if still too big
        final_chunks = []
        for chunk_text, chunk_pages in chunks:
            if len(chunk_text.split()) > current_max * 1.5:
                sub_chunks = self._force_split(chunk_text, chunk_pages)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append((chunk_text, chunk_pages))

        return final_chunks

    def _force_split(self, text: str, page_range: list) -> List[tuple]:
        """
        Force-split text at sentence boundaries.
        """
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_words = []
        current_count = 0

        for sentence in sentences:
            sent_words = sentence.split()
            sent_count = len(sent_words)

            if current_count + sent_count > self.target_chunk_size \
                    and current_count >= self.min_chunk_size:
                chunk_text = ' '.join(current_words)
                chunks.append((chunk_text, page_range))

                overlap = current_words[-self.overlap_size:] \
                    if len(current_words) > self.overlap_size else []
                current_words = overlap + sent_words
                current_count = len(current_words)
            else:
                current_words.extend(sent_words)
                current_count += sent_count

        if current_words:
            chunk_text = ' '.join(current_words)
            chunks.append((chunk_text, page_range))

        return chunks

    def _get_page_range(
        self,
        start_pos: int,
        end_pos: int,
        page_positions: list
    ) -> list:
        start_page = page_positions[0][1]
        end_page = page_positions[-1][1]

        for i, (pos, page_num) in enumerate(page_positions):
            if pos <= start_pos:
                start_page = page_num
            if pos <= end_pos:
                end_page = page_num

        return [start_page, end_page]
