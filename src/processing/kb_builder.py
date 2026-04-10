"""
Knowledge Base Builder Module
==============================
Orchestrates the full pipeline: reads extracted JSONs, cleans text,
chunks documents, and produces the unified knowledge base.

Category detection uses the ACTUAL PDF folder structure as the primary
source of truth, with keyword-based fallback for unmapped files.
"""

import os
import json
import hashlib
from datetime import datetime
from collections import defaultdict

from src.processing.text_cleaner import TextCleaner
from src.processing.chunking import SmartChunker


# Mapping from folder names to category labels
FOLDER_TO_CATEGORY = {
    'Blood_cancer_pdfs': 'blood_cancer',
    'breast_cancer_pdfs': 'breast_cancer',
    'cancer_books_pdfs': 'cancer_books',
    'lung_cancer_pdfs': 'lung_cancer',
    'scanned_pdfs': 'scanned',
}

# Known duplicate files (keep the one without "(1)")
DUPLICATE_SUFFIXES = [' (1)']


def _build_pdf_folder_map(project_root: str) -> dict:
    """
    Scan all PDF folders and build a map: pdf_filename -> category.

    This is the most reliable way to determine category because many
    PDF files have cryptic hash-based names (e.g. '0c50efd2439df913b620ab71aa316087.pdf')
    that give no clue about their content.

    Args:
        project_root: Path to the project root directory

    Returns:
        Dict mapping PDF filename -> category string
    """
    pdf_to_category = {}

    for folder_name, category in FOLDER_TO_CATEGORY.items():
        folder_path = os.path.join(project_root, folder_name)
        if not os.path.isdir(folder_path):
            continue

        for fname in os.listdir(folder_path):
            if fname.lower().endswith('.pdf'):
                # For scanned_pdfs, the files are typically copies from
                # other folders. We'll handle them but prefer the original
                # folder's category if the file also exists elsewhere.
                if category == 'scanned':
                    # Only map if not already mapped from a primary folder
                    if fname not in pdf_to_category:
                        pdf_to_category[fname] = 'cancer_books'  # safe default
                else:
                    pdf_to_category[fname] = category

    return pdf_to_category


class KnowledgeBaseBuilder:
    """Builds a unified knowledge base from extracted PDF JSONs."""

    def __init__(
        self,
        input_folder: str = 'extracted_json',
        output_folder: str = 'knowledge_base',
        pdf_folders_root: str = '.',
        chunk_size: int = 700,
        overlap: int = 100
    ):
        self.input_folder = input_folder
        self.output_folder = output_folder

        self.cleaner = TextCleaner()
        self.chunker = SmartChunker(
            target_chunk_size=chunk_size,
            min_chunk_size=100,
            max_chunk_size=1200,
            overlap_size=overlap
        )

        self.all_chunks = []
        self.stats = defaultdict(int)
        self.processed_files = []
        self.skipped_files = []
        self.errors = []

        # Build the folder-based category map (primary)
        self.pdf_category_map = _build_pdf_folder_map(pdf_folders_root)
        print(f"  📂 Folder map: {len(self.pdf_category_map)} PDFs mapped from source folders")

        os.makedirs(output_folder, exist_ok=True)

    def detect_category(self, filename: str, source_file: str = None) -> str:
        """
        Detect the cancer category — folder-based first, keyword fallback.

        Priority:
        1. Look up the original PDF filename in the folder map
        2. Fall back to keyword matching on filename
        3. Default to 'cancer_books' (safe default for medical content)
        """
        # Try source_file (original PDF name from JSON metadata)
        if source_file and source_file in self.pdf_category_map:
            return self.pdf_category_map[source_file]

        # Try json filename -> pdf filename conversion
        pdf_name = filename.replace('.json', '.pdf')
        if pdf_name in self.pdf_category_map:
            return self.pdf_category_map[pdf_name]

        # Fallback: keyword-based detection
        name_lower = filename.lower()

        if any(kw in name_lower for kw in [
            'breast', 'mammog', 'dcis', 'lumpectomy', 'mastectomy',
            'breastcancer', 'breast_cancer', 'breast-cancer',
            'carcinoma   breast', 'carcinoma-breast'
        ]):
            return 'breast_cancer'

        if any(kw in name_lower for kw in [
            'lung', 'pulmon', 'nsclc', 'sclc', 'non_small',
            'lungcancer', 'lung_cancer', 'lung-cancer',
            'lungevity'
        ]):
            return 'lung_cancer'

        if any(kw in name_lower for kw in [
            'blood', 'leuk', 'lymph', 'myelom', 'hodgkin',
            'hematol', 'haematol', 'lbc-', 'wyntk_leuk'
        ]):
            return 'blood_cancer'

        if any(kw in name_lower for kw in [
            'oncol', 'cancer', 'carcinom', 'tumor', 'tumour',
            'staging', 'pathology', 'chemotherapy', 'radiation',
            'robbins', 'fonc-', 'prostate'
        ]):
            return 'cancer_books'

        # Default for medical PDFs from this project
        return 'cancer_books'

    def is_duplicate(self, filename: str) -> bool:
        """Check if a file is a known duplicate (has '(1)' in name)."""
        base = filename.replace('.json', '')
        for suffix in DUPLICATE_SUFFIXES:
            if suffix in base:
                # Check if the original (without suffix) exists
                original = base.replace(suffix, '') + '.json'
                original_path = os.path.join(self.input_folder, original)
                if os.path.exists(original_path):
                    return True
        return False

    def process_single_file(self, json_path: str) -> list:
        """
        Process a single extracted JSON file into chunks.

        Args:
            json_path: Path to the extracted JSON file

        Returns:
            List of chunk dicts
        """
        filename = os.path.basename(json_path)

        # Load JSON
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Get pages
        pages = data.get('content', data.get('pages', []))
        if not pages:
            return []

        # Detect category using both filename and source file from metadata
        source_file = data.get('file_name', filename.replace('.json', '.pdf'))
        category = self.detect_category(filename, source_file=source_file)

        # Clean pages
        cleaned_pages = self.cleaner.clean_document_pages(pages)

        if not cleaned_pages:
            return []

        # Chunk the document
        chunks = self.chunker.chunk_document(
            pages=cleaned_pages,
            source_file=source_file,
            category=category
        )

        return chunks

    def build(self, progress_callback=None) -> dict:
        """
        Build the complete knowledge base.

        Args:
            progress_callback: Optional callback(current, total, filename)

        Returns:
            Knowledge base dict
        """
        # Get all JSON files
        json_files = sorted([
            f for f in os.listdir(self.input_folder)
            if f.endswith('.json')
        ])

        total = len(json_files)
        print(f"\n{'='*60}")
        print(f"  Knowledge Base Builder")
        print(f"  Found {total} JSON files to process")
        print(f"{'='*60}\n")

        # Track chunk IDs per category for unique numbering
        category_counters = defaultdict(int)

        for i, json_file in enumerate(json_files):
            json_path = os.path.join(self.input_folder, json_file)

            # Skip duplicates
            if self.is_duplicate(json_file):
                self.skipped_files.append((json_file, 'duplicate'))
                self.stats['skipped_duplicates'] += 1
                continue

            try:
                chunks = self.process_single_file(json_path)

                if not chunks:
                    self.skipped_files.append((json_file, 'empty_after_cleaning'))
                    self.stats['skipped_empty'] += 1
                    continue

                # Re-number chunk IDs to be globally unique
                for chunk in chunks:
                    cat = chunk['category']
                    category_counters[cat] += 1
                    chunk['chunk_id'] = f"{cat}_{category_counters[cat]:05d}"

                self.all_chunks.extend(chunks)
                self.processed_files.append(json_file)
                self.stats['processed'] += 1
                self.stats[f'cat_{chunks[0]["category"]}'] += len(chunks)

                if progress_callback:
                    progress_callback(i + 1, total, json_file)

            except Exception as e:
                self.errors.append((json_file, str(e)))
                self.stats['errors'] += 1
                print(f"  ❌ Error processing {json_file}: {e}")

        # Load and integrate image chunks if available
        image_chunks_path = os.path.join(self.output_folder, 'image_chunks.json')
        if os.path.exists(image_chunks_path):
            try:
                with open(image_chunks_path, 'r', encoding='utf-8') as f:
                    img_data = json.load(f)
                img_chunks = img_data.get('chunks', [])

                if img_chunks:
                    print(f"\n  🖼️  Loading {len(img_chunks)} image chunks...")
                    for chunk in img_chunks:
                        cat = chunk.get('category', 'cancer_books')
                        category_counters[cat] += 1
                        chunk['chunk_id'] = f"{cat}_img_{category_counters[cat]:05d}"
                        if 'content_type' not in chunk:
                            chunk['content_type'] = 'image'

                    self.all_chunks.extend(img_chunks)
                    self.stats['image_chunks'] = len(img_chunks)
                    print(f"  ✅ Merged {len(img_chunks)} image chunks into knowledge base")
            except Exception as e:
                print(f"  ⚠️ Could not load image chunks: {e}")
        else:
            print(f"\n  ℹ️  No image chunks found. Run 'python analyze_images.py' first to add image understanding.")

        # Build the knowledge base structure
        kb = self._build_kb_structure()

        # Build the index
        index = self._build_index()

        # Save outputs
        self._save_outputs(kb, index)

        # Print report
        self._print_report()

        return kb

    def _build_kb_structure(self) -> dict:
        """Build the final knowledge base JSON structure."""
        categories = list(set(c['category'] for c in self.all_chunks))
        categories.sort()

        return {
            'metadata': {
                'total_documents': len(self.processed_files),
                'total_chunks': len(self.all_chunks),
                'categories': categories,
                'created_at': datetime.now().isoformat(),
                'version': '1.0',
                'chunk_config': {
                    'target_size': self.chunker.target_chunk_size,
                    'min_size': self.chunker.min_chunk_size,
                    'max_size': self.chunker.max_chunk_size,
                    'overlap': self.chunker.overlap_size
                }
            },
            'chunks': self.all_chunks
        }

    def _build_index(self) -> dict:
        """Build the lookup index for fast queries."""
        by_category = defaultdict(list)
        by_source = defaultdict(list)
        by_topic = defaultdict(list)
        category_word_counts = defaultdict(int)

        for chunk in self.all_chunks:
            by_category[chunk['category']].append(chunk['chunk_id'])
            by_source[chunk['source_file']].append(chunk['chunk_id'])
            category_word_counts[chunk['category']] += chunk['word_count']
            
            # Index by topics if available
            if 'topics' in chunk:
                for topic in chunk['topics']:
                    by_topic[topic].append(chunk['chunk_id'])

        total_words = sum(c['word_count'] for c in self.all_chunks)
        avg_chunk_size = (
            total_words / len(self.all_chunks)
            if self.all_chunks else 0
        )

        return {
            'by_category': dict(by_category),
            'by_source': dict(by_source),
            'by_topic': dict(by_topic),
            'statistics': {
                'total_chunks': len(self.all_chunks),
                'total_words': total_words,
                'avg_chunk_size': round(avg_chunk_size, 1),
                'chunks_per_category': {
                    cat: len(ids)
                    for cat, ids in by_category.items()
                },
                'chunks_per_topic': {
                    topic: len(ids)
                    for topic, ids in by_topic.items()
                },
                'words_per_category': dict(category_word_counts),
                'documents_processed': len(self.processed_files),
                'documents_skipped': len(self.skipped_files),
                'errors': len(self.errors)
            }
        }

    def _save_outputs(self, kb: dict, index: dict):
        """Save the knowledge base and index to disk."""
        # Save main knowledge base
        kb_path = os.path.join(self.output_folder, 'cancer_knowledge_base.json')
        with open(kb_path, 'w', encoding='utf-8') as f:
            json.dump(kb, f, indent=2, ensure_ascii=False)
        print(f"\n  📦 Knowledge base saved: {kb_path}")
        print(f"     Size: {os.path.getsize(kb_path) / (1024*1024):.1f} MB")

        # Save index
        index_path = os.path.join(self.output_folder, 'kb_index.json')
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        print(f"  📋 Index saved: {index_path}")

        # Save error/skip report
        report_path = os.path.join(self.output_folder, 'build_report.json')
        report = {
            'processed_files': self.processed_files,
            'skipped_files': [
                {'file': f, 'reason': r}
                for f, r in self.skipped_files
            ],
            'errors': [
                {'file': f, 'error': e}
                for f, e in self.errors
            ],
            'statistics': dict(self.stats),
            'built_at': datetime.now().isoformat()
        }
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"  📊 Report saved: {report_path}")

    def _print_report(self):
        """Print a summary report to console."""
        print(f"\n{'='*60}")
        print(f"  BUILD COMPLETE")
        print(f"{'='*60}")
        print(f"  ✅ Processed:        {self.stats['processed']} files")
        print(f"  📄 Total chunks:     {len(self.all_chunks)}")
        print(f"  🔁 Skipped (dupes):  {self.stats.get('skipped_duplicates', 0)}")
        print(f"  📭 Skipped (empty):  {self.stats.get('skipped_empty', 0)}")
        print(f"  ❌ Errors:           {len(self.errors)}")

        if self.all_chunks:
            total_words = sum(c['word_count'] for c in self.all_chunks)
            avg_words = total_words / len(self.all_chunks)
            print(f"\n  📊 Total words:      {total_words:,}")
            print(f"  📊 Avg chunk size:   {avg_words:.0f} words")

            print(f"\n  📁 Chunks per category:")
            categories = defaultdict(int)
            for c in self.all_chunks:
                categories[c['category']] += 1
            for cat, count in sorted(categories.items()):
                print(f"     {cat:20s}: {count:,} chunks")

            print(f"\n  📁 Chunks per topic:")
            topics = defaultdict(int)
            for c in self.all_chunks:
                for topic in c.get('topics', []):
                    topics[topic] += 1
            for topic, count in sorted(topics.items()):
                print(f"     {topic:20s}: {count:,} chunks")

        if self.errors:
            print(f"\n  ⚠️  Error details:")
            for fname, err in self.errors[:10]:
                print(f"     {fname}: {err[:80]}")
            if len(self.errors) > 10:
                print(f"     ... and {len(self.errors) - 10} more")

        print(f"\n{'='*60}\n")
