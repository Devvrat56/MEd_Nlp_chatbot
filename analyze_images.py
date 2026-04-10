#!/usr/bin/env python3
"""
Analyze Images from PDFs (Gemini Vision)
=========================================
Extracts images from cancer PDFs, filters out junk,
and uses Google's Gemini 1.5 Flash to generate structured
medical descriptions from charts and diagrams.

Usage:
    python analyze_images.py --test 10
"""

import sys
import os
import argparse
import time
import json

# Ensure we can import from the current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from knowledge_base.image_extractor import ImageExtractor
from knowledge_base.image_analyzer import ImageAnalyzer

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# PDF folders and their categories
PDF_FOLDERS = {
    'Blood_cancer_pdfs': 'blood_cancer',
    'breast_cancer_pdfs': 'breast_cancer',
    'cancer_books_pdfs': 'cancer_books',
    'lung_cancer_pdfs': 'lung_cancer',
}

def parse_args():
    parser = argparse.ArgumentParser(description='Extract and analyze images from cancer PDFs using Gemini Vision')
    parser.add_argument('--category', '-c', type=str, choices=list(PDF_FOLDERS.values()), help='Process only a specific category')
    parser.add_argument('--test', '-t', type=int, default=0, help='Test mode: analyze only N images')
    parser.add_argument('--skip-extraction', action='store_true', help='Skip image extraction, use existing registry')
    parser.add_argument('--api-key', type=str, help='Gemini API key (optional if set in .env)')
    return parser.parse_args()

def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  📷 Cancer PDF Image Analyzer (Gemini Vision)")
    print("  🔍 Native Medical Diagram Interpretation")
    print("=" * 60)

    start_time = time.time()

    # ========================
    # STAGE 1: Extract/Load
    # ========================
    registry_path = 'extracted_images/image_registry.json'

    if args.skip_extraction and os.path.exists(registry_path):
        print("\n  ⏩ Skipping extraction, loading existing registry...")
        with open(registry_path, 'r') as f:
            registry_data = json.load(f)
        image_registry = registry_data['images']
        print(f"  📋 Loaded {len(image_registry)} images from registry")
    else:
        print("\n  📤 Stage 1: Extracting images from PDFs...")
        extractor = ImageExtractor(output_folder='extracted_images')
        
        folders = PDF_FOLDERS.copy()
        if args.category:
            folders = {k: v for k, v in folders.items() if v == args.category}

        if HAS_TQDM:
            total_pdfs = sum(len([f for f in os.listdir(folder) if f.lower().endswith('.pdf')]) for folder in folders.keys() if os.path.isdir(folder))
            pbar = tqdm(total=total_pdfs, desc="Extracting images", unit="pdf")
            def extract_progress(current, total, filename):
                pbar.update(1)
                pbar.set_postfix_str(filename[:30])
            image_registry = extractor.extract_from_all_pdfs(folders, progress_callback=extract_progress)
            pbar.close()
        else:
            image_registry = extractor.extract_from_all_pdfs(folders)

        extractor.save_registry()
        extractor.print_report()

    # ========================
    # STAGE 2: Analyze
    # ========================
    print("\n  🔬 Stage 2: High-Quality Analysis...")
    if args.test > 0:
        print(f"  🧪 TEST MODE: Analyzing only {args.test} images")
        image_registry = image_registry[:args.test]

    try:
        analyzer = ImageAnalyzer(api_key=args.api_key)
    except Exception as e:
        print(f"\n  ❌ {e}")
        return

    if HAS_TQDM:
        pbar = tqdm(total=len(image_registry), desc="Analyzing", unit="img")
        def analyze_progress(current, total, info):
            pbar.update(1)
            pbar.set_postfix_str(info[:35])
        analyzed = analyzer.analyze_batch(image_registry, progress_callback=analyze_progress)
        pbar.close()
    else:
        analyzed = analyzer.analyze_batch(image_registry)

    # Save results
    analyzer.save_results()

    # Generate image chunks
    image_chunks = analyzer.get_image_chunks()
    chunks_path = 'knowledge_base/image_chunks.json'
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump({'total_image_chunks': len(image_chunks), 'chunks': image_chunks}, f, indent=2, ensure_ascii=False)
    print(f"  📦 Image chunks saved: {chunks_path} ({len(image_chunks)} chunks)")

    # ========================
    # Summary
    # ========================
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  ✅ IMAGE ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"  ⏱️  Total time: {elapsed:.1f} seconds")
    print(f"  📚 Image chunks for KB: {len(image_chunks)}")
    print(f"\n  📌 Next step: Rebuild knowledge base to include image chunks:")
    print(f"     python build_knowledge_base.py")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()
