#!/usr/bin/env python3
"""
Build Knowledge Base
====================
Main entry point to build the chatbot knowledge base from extracted PDF JSONs.

Usage:
    python build_knowledge_base.py

This reads all JSON files from 'extracted_json/' folder, cleans the text,
chunks it intelligently, and produces:
    - knowledge_base/cancer_knowledge_base.json  (main knowledge base)
    - knowledge_base/kb_index.json               (lookup index)
    - knowledge_base/build_report.json           (processing report)
"""

import sys
import os
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from knowledge_base.kb_builder import KnowledgeBaseBuilder

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def main():
    print("\n" + "=" * 60)
    print("  🏗️  Cancer Chatbot Knowledge Base Builder")
    print("  Pure Python | No Open-Source LLMs")
    print("=" * 60)

    start_time = time.time()

    # Initialize builder
    builder = KnowledgeBaseBuilder(
        input_folder='extracted_json',
        output_folder='knowledge_base',
        pdf_folders_root='.',
        chunk_size=700,
        overlap=100
    )

    # Progress tracking
    if HAS_TQDM:
        json_files = [
            f for f in os.listdir('extracted_json')
            if f.endswith('.json')
        ]
        pbar = tqdm(total=len(json_files), desc="Building KB", unit="file")

        def progress(current, total, filename):
            pbar.update(1)
            pbar.set_postfix_str(filename[:40])

        kb = builder.build(progress_callback=progress)
        pbar.close()
    else:
        # Simple progress without tqdm
        def progress(current, total, filename):
            if current % 10 == 0 or current == total:
                pct = current / total * 100
                print(f"  [{current}/{total}] {pct:.0f}% - {filename[:50]}")

        kb = builder.build(progress_callback=progress)

    elapsed = time.time() - start_time
    print(f"  ⏱️  Total time: {elapsed:.1f} seconds")
    print(f"\n  🎯 Knowledge base is ready for your chatbot!")
    print(f"     Load it from: knowledge_base/cancer_knowledge_base.json")
    print()


if __name__ == '__main__':
    main()
