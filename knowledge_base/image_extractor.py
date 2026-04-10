"""
Image Extractor Module
=======================
Extracts images from PDF files using PyMuPDF, filters out junk
(logos, tiny icons, decorative elements), and saves meaningful
medical images for analysis.
"""

import os
import io
import json
import hashlib
import fitz  # PyMuPDF
from PIL import Image
from collections import defaultdict


# Minimum dimensions to keep an image (filters out tiny icons/logos)
MIN_WIDTH = 80
MIN_HEIGHT = 80

# Minimum file size in bytes (filters out tiny decorative elements)
MIN_FILE_SIZE = 3000  # ~3KB

# Maximum images to extract per page (avoid overload from tiled backgrounds)
MAX_IMAGES_PER_PAGE = 15

# Image types we can handle
SUPPORTED_EXTENSIONS = {'png', 'jpeg', 'jpg', 'bmp', 'tiff', 'webp'}


class ImageExtractor:
    """Extracts and filters meaningful images from PDF files."""

    def __init__(
        self,
        output_folder: str = 'extracted_images',
        min_width: int = MIN_WIDTH,
        min_height: int = MIN_HEIGHT,
        min_file_size: int = MIN_FILE_SIZE
    ):
        self.output_folder = output_folder
        self.min_width = min_width
        self.min_height = min_height
        self.min_file_size = min_file_size

        os.makedirs(output_folder, exist_ok=True)

        # Track extracted images
        self.image_registry = []  # List of image metadata dicts
        self.stats = defaultdict(int)

    def extract_from_pdf(self, pdf_path: str, category: str = 'unknown') -> list:
        """
        Extract all meaningful images from a PDF file.

        Args:
            pdf_path: Path to the PDF file
            category: Cancer category for metadata

        Returns:
            List of image metadata dicts
        """
        images = []
        pdf_name = os.path.basename(pdf_path)
        base_name = os.path.splitext(pdf_name)[0]

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"  ⚠️ Cannot open {pdf_name}: {e}")
            self.stats['open_errors'] += 1
            return []

        seen_hashes = set()  # Deduplicate identical images within a PDF

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            image_list = page.get_images(full=True)

            if len(image_list) > MAX_IMAGES_PER_PAGE:
                self.stats['pages_with_too_many_images'] += 1
                image_list = image_list[:MAX_IMAGES_PER_PAGE]

            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]

                try:
                    base_image = doc.extract_image(xref)
                    if not base_image:
                        continue

                    image_bytes = base_image["image"]
                    image_ext = base_image.get("ext", "png")

                    if image_ext.lower() not in SUPPORTED_EXTENSIONS:
                        self.stats['unsupported_format'] += 1
                        continue

                    # Filter by file size
                    if len(image_bytes) < self.min_file_size:
                        self.stats['too_small_filesize'] += 1
                        continue

                    # Deduplicate by hash
                    img_hash = hashlib.md5(image_bytes).hexdigest()[:12]
                    if img_hash in seen_hashes:
                        self.stats['duplicates_within_pdf'] += 1
                        continue
                    seen_hashes.add(img_hash)

                    # Check dimensions
                    try:
                        pil_img = Image.open(io.BytesIO(image_bytes))
                        width, height = pil_img.size
                    except Exception:
                        self.stats['corrupt_images'] += 1
                        continue

                    if width < self.min_width or height < self.min_height:
                        self.stats['too_small_dimensions'] += 1
                        continue

                    # Filter out likely logos/icons (very narrow aspect ratios)
                    aspect_ratio = max(width, height) / max(min(width, height), 1)
                    if aspect_ratio > 10:
                        # Very elongated — likely a decorative line/banner
                        self.stats['decorative_filtered'] += 1
                        continue

                    # Save the image
                    img_filename = f"{base_name}_p{page_idx+1}_img{img_idx}.{image_ext}"
                    img_path = os.path.join(self.output_folder, img_filename)

                    with open(img_path, 'wb') as f:
                        f.write(image_bytes)

                    # Create metadata entry
                    img_meta = {
                        'image_path': img_path,
                        'image_filename': img_filename,
                        'source_pdf': pdf_name,
                        'category': category,
                        'page_number': page_idx + 1,
                        'width': width,
                        'height': height,
                        'file_size_bytes': len(image_bytes),
                        'format': image_ext,
                        'hash': img_hash
                    }

                    images.append(img_meta)
                    self.stats['extracted'] += 1

                except Exception as e:
                    self.stats['extraction_errors'] += 1
                    continue

        doc.close()
        return images

    def extract_from_all_pdfs(
        self,
        pdf_folders: dict,
        progress_callback=None
    ) -> list:
        """
        Extract images from all PDFs across multiple folders.

        Args:
            pdf_folders: Dict of {folder_path: category_name}
            progress_callback: Optional callback(current, total, filename)

        Returns:
            List of all image metadata dicts
        """
        # Collect all PDF files
        all_pdfs = []
        for folder, category in pdf_folders.items():
            if not os.path.isdir(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith('.pdf'):
                    all_pdfs.append((os.path.join(folder, fname), category))

        total = len(all_pdfs)
        print(f"\n  📷 Image Extractor: {total} PDFs to scan")

        all_images = []
        for i, (pdf_path, category) in enumerate(all_pdfs):
            images = self.extract_from_pdf(pdf_path, category)
            all_images.extend(images)

            if progress_callback:
                progress_callback(i + 1, total, os.path.basename(pdf_path))

        self.image_registry = all_images
        return all_images

    def save_registry(self, output_path: str = None):
        """Save the image registry (metadata for all extracted images)."""
        if output_path is None:
            output_path = os.path.join(self.output_folder, 'image_registry.json')

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'total_images': len(self.image_registry),
                'statistics': dict(self.stats),
                'images': self.image_registry
            }, f, indent=2, ensure_ascii=False)

        print(f"  📋 Image registry saved: {output_path}")
        return output_path

    def print_report(self):
        """Print extraction statistics."""
        print(f"\n  {'='*50}")
        print(f"  IMAGE EXTRACTION REPORT")
        print(f"  {'='*50}")
        print(f"  ✅ Meaningful images extracted: {self.stats.get('extracted', 0)}")
        print(f"  🗑️  Filtered (too small):        {self.stats.get('too_small_dimensions', 0) + self.stats.get('too_small_filesize', 0)}")
        print(f"  🗑️  Filtered (decorative):       {self.stats.get('decorative_filtered', 0)}")
        print(f"  🔁 Filtered (duplicates):        {self.stats.get('duplicates_within_pdf', 0)}")
        print(f"  ❌ Errors:                       {self.stats.get('extraction_errors', 0) + self.stats.get('corrupt_images', 0)}")

        if self.image_registry:
            # Category breakdown
            by_cat = defaultdict(int)
            for img in self.image_registry:
                by_cat[img['category']] += 1
            print(f"\n  📁 Images per category:")
            for cat, count in sorted(by_cat.items()):
                print(f"     {cat:20s}: {count:,}")

        print(f"  {'='*50}\n")
