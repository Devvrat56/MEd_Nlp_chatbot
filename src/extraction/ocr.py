"""
OCR and Text Extraction Module
==============================
Handles extraction of text from PDFs using PyMuPDF (standard) 
and Tesseract (OCR for scanned pages).
"""

import os
import fitz  # PyMuPDF
import json
import pytesseract
import cv2
import numpy as np
from pdf2image import convert_from_path
from tqdm import tqdm

class PDFExtractor:
    """Extracts text from both standard and scanned PDFs."""
    
    def __init__(self, output_folder="extracted_json"):
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)

    def is_text_pdf(self, pdf_path):
        """Check if PDF has selectable text."""
        doc = fitz.open(pdf_path)
        for page in doc:
            if page.get_text().strip():
                return True
        return False

    def extract_text_pdf(self, pdf_path):
        """Extract text from normal PDF."""
        doc = fitz.open(pdf_path)
        data = []
        for i, page in enumerate(doc):
            text = page.get_text()
            data.append({
                "page": i + 1,
                "text": text,
                "type": "text"
            })
        return data

    def extract_scanned_pdf(self, pdf_path):
        """Extract text using OCR."""
        images = convert_from_path(pdf_path, dpi=300)
        data = []
        for i, img in enumerate(images):
            img_np = np.array(img)
            # Preprocess for OCR
            gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
            text = pytesseract.image_to_string(thresh)
            data.append({
                "page": i + 1,
                "text": text,
                "type": "ocr"
            })
        return data

    def process_pdf(self, pdf_path):
        """Main entry point for processing a single PDF."""
        if self.is_text_pdf(pdf_path):
            content = self.extract_text_pdf(pdf_path)
        else:
            content = self.extract_scanned_pdf(pdf_path)

        result = {
            "file_name": os.path.basename(pdf_path),
            "num_pages": len(content),
            "content": content
        }
        return result

    def process_folders(self, input_folders):
        """Process all PDFs in the given list of folders."""
        for folder in input_folders:
            if not os.path.exists(folder):
                print(f"⚠️ Folder not found: {folder}, skipping...")
                continue

            pdf_files = [f for f in os.listdir(folder) if f.endswith(".pdf")]
            print(f"\n📂 Processing folder: {folder} ({len(pdf_files)} PDFs)")

            for file in tqdm(pdf_files, desc=folder):
                pdf_path = os.path.join(folder, file)
                try:
                    result = self.process_pdf(pdf_path)
                    json_path = os.path.join(
                        self.output_folder,
                        file.replace(".pdf", ".json")
                    )
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(result, f, indent=4, ensure_ascii=False)
                except Exception as e:
                    print(f"❌ Error processing {file}: {e}")
