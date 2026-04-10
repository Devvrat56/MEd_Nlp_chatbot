# # import os
# # import json
# # from tqdm import tqdm
# # import fitz  # PyMuPDF
# # from groq import Groq

# # # ==============================
# # # 🔑 CONFIG
# # # ==============================

# # GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"

# # INPUT_FOLDERS = [
# #     "Blood_cancer_pdfs",
# #     "cancer_books_pdfs",
# #     "lung_cancer_pdfs"
# # ]

# # OUTPUT_FOLDER = "extracted_json"

# # os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# # client = Groq(api_key=GROQ_API_KEY)

# # # ==============================
# # # 📄 PDF TEXT EXTRACTION
# # # ==============================

# # def extract_text_from_pdf(pdf_path):
# #     doc = fitz.open(pdf_path)
# #     full_text = ""

# #     for page in doc:
# #         full_text += page.get_text()

# #     return full_text


# # # ==============================
# # # 🤖 LLM STRUCTURING FUNCTION
# # # ==============================

# # def structure_text_with_llm(text):
# #     prompt = f"""
# #     Extract structured medical information from the following oncology text.

# #     Return JSON with:
# #     - title
# #     - disease
# #     - symptoms
# #     - causes
# #     - diagnosis
# #     - treatment
# #     - medications
# #     - prevention

# #     TEXT:
# #     {text[:8000]}  # limit to avoid token overflow
# #     """

# #     response = client.chat.completions.create(
# #         model="llama3-70b-8192lama-3.1-70b-versatile",
# #         messages=[
# #             {"role": "user", "content": prompt}
# #         ],
# #         temperature=0.2
# #     )

# #     return response.choices[0].message.content


# # # ==============================
# # # 🔄 MAIN PIPELINE
# # # ==============================

# # def process_all_pdfs():
# #     for folder in INPUT_FOLDERS:
# #         if not os.path.exists(folder):
# #             print(f"⚠️ Folder not found: {folder}")
# #             continue

# #         for file in tqdm(os.listdir(folder)):
# #             if file.endswith(".pdf"):
# #                 pdf_path = os.path.join(folder, file)

# #                 try:
# #                     print(f"\n📄 Processing: {file}")

# #                     # Step 1: Extract raw text
# #                     raw_text = extract_text_from_pdf(pdf_path)

# #                     if len(raw_text.strip()) == 0:
# #                         print("❌ Empty PDF, skipping...")
# #                         continue

# #                     # Step 2: LLM structuring
# #                     structured_output = structure_text_with_llm(raw_text)

# #                     # Step 3: Convert to JSON safely
# #                     try:
# #                         structured_json = json.loads(structured_output)
# #                     except:
# #                         structured_json = {
# #                             "raw_output": structured_output
# #                         }

# #                     # Step 4: Save JSON
# #                     output_file = os.path.join(
# #                         OUTPUT_FOLDER,
# #                         file.replace(".pdf", ".json")
# #                     )

# #                     with open(output_file, "w", encoding="utf-8") as f:
# #                         json.dump(structured_json, f, indent=4)

# #                     print(f"✅ Saved: {output_file}")

# #                 except Exception as e:
# #                     print(f"❌ Error processing {file}: {e}")


# # # ==============================
# # # 🚀 RUN
# # # ==============================

# # if __name__ == "__main__":
# #     process_all_pdfs()
# import os
# import json
# import fitz  # PyMuPDF
# import pytesseract
# from PIL import Image
# from pdf2image import convert_from_path
# from tqdm import tqdm

# PDF_FOLDER = "Blood_cancer_pdfs"
# OUTPUT_FOLDER = "extracted_json"
# IMAGE_FOLDER = "extracted_images"

# os.makedirs(OUTPUT_FOLDER, exist_ok=True)
# os.makedirs(IMAGE_FOLDER, exist_ok=True)


# def extract_text_blocks(page):
#     blocks_data = []
#     blocks = page.get_text("blocks")

#     for b in blocks:
#         blocks_data.append({
#             "bbox": b[:4],
#             "text": b[4].strip()
#         })

#     return blocks_data


# def extract_images(doc, page_index, file_name):
#     images_info = []
#     page = doc[page_index]
#     image_list = page.get_images(full=True)

#     for img_index, img in enumerate(image_list):
#         xref = img[0]
#         base_image = doc.extract_image(xref)

#         image_bytes = base_image["image"]
#         image_ext = base_image["ext"]

#         img_name = f"{file_name}_page{page_index+1}_{img_index}.{image_ext}"
#         img_path = os.path.join(IMAGE_FOLDER, img_name)

#         with open(img_path, "wb") as f:
#             f.write(image_bytes)

#         images_info.append({
#             "image_path": img_path
#         })

#     return images_info


# def ocr_page(pdf_path, page_num):
#     images = convert_from_path(pdf_path, first_page=page_num+1, last_page=page_num+1)
#     return pytesseract.image_to_string(images[0])


# def extract_pdf(pdf_path):
#     doc = fitz.open(pdf_path)

#     pdf_data = {
#         "metadata": {
#             "pages": len(doc),
#             "title": doc.metadata.get("title"),
#             "author": doc.metadata.get("author")
#         },
#         "pages": []
#     }

#     for i in range(len(doc)):
#         page = doc[i]

#         text = page.get_text()
#         blocks = extract_text_blocks(page)
#         images = extract_images(doc, i, os.path.basename(pdf_path))

#         # OCR fallback if no text
#         if not text.strip():
#             print(f"⚠️ OCR used on page {i+1}")
#             text = ocr_page(pdf_path, i)

#         page_data = {
#             "page_number": i + 1,
#             "text": text,
#             "blocks": blocks,
#             "images": images
#         }

#         pdf_data["pages"].append(page_data)

#     doc.close()
#     return pdf_data


# def save_json(file_name, data):
#     output_path = os.path.join(
#         OUTPUT_FOLDER,
#         file_name.replace(".pdf", ".json")
#     )

#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump(data, f, indent=4)


# def process_all_pdfs():
#     pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]

#     for pdf_file in tqdm(pdf_files):
#         print(f"\n📄 Processing: {pdf_file}")

#         pdf_path = os.path.join(PDF_FOLDER, pdf_file)

#         try:
#             data = extract_pdf(pdf_path)

#             save_json(pdf_file, {
#                 "file_name": pdf_file,
#                 **data
#             })

#             print("✅ Extraction complete")

#         except Exception as e:
#             print(f"❌ Error: {e}")


# if __name__ == "__main__":
#     process_all_pdfs()
import os
import fitz  # PyMuPDF
import json
import pytesseract
import cv2
import numpy as np
from pdf2image import convert_from_path
from tqdm import tqdm

# Paths
INPUT_FOLDERS = [
    "Blood_cancer_pdfs",
    "breast_cancer_pdfs",
    "cancer_books_pdfs",
    "lung_cancer_pdfs",
    "scanned_pdfs",
]
OUTPUT_FOLDER = "extracted_json"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def is_text_pdf(pdf_path):
    """Check if PDF has selectable text"""
    doc = fitz.open(pdf_path)
    for page in doc:
        if page.get_text().strip():
            return True
    return False


def extract_text_pdf(pdf_path):
    """Extract text from normal PDF"""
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


def extract_scanned_pdf(pdf_path):
    """Extract text using OCR"""
    images = convert_from_path(pdf_path, dpi=300)
    data = []

    for i, img in enumerate(images):
        img_np = np.array(img)

        # Preprocess (important for OCR accuracy)
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

        text = pytesseract.image_to_string(thresh)

        data.append({
            "page": i + 1,
            "text": text,
            "type": "ocr"
        })

    return data


def process_pdf(pdf_path):
    print(f"Processing: {pdf_path}")

    if is_text_pdf(pdf_path):
        content = extract_text_pdf(pdf_path)
    else:
        content = extract_scanned_pdf(pdf_path)

    result = {
        "file_name": os.path.basename(pdf_path),
        "num_pages": len(content),
        "content": content
    }

    return result


def main():
    for folder in INPUT_FOLDERS:
        if not os.path.exists(folder):
            print(f"⚠️ Folder not found: {folder}, skipping...")
            continue

        pdf_files = [f for f in os.listdir(folder) if f.endswith(".pdf")]
        print(f"\n📂 Processing folder: {folder} ({len(pdf_files)} PDFs)")

        for file in tqdm(pdf_files, desc=folder):
            pdf_path = os.path.join(folder, file)

            try:
                result = process_pdf(pdf_path)

                json_path = os.path.join(
                    OUTPUT_FOLDER,
                    file.replace(".pdf", ".json")
                )

                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=4, ensure_ascii=False)

            except Exception as e:
                print(f"❌ Error processing {file}: {e}")

    print("✅ All PDFs converted to JSON!")


if __name__ == "__main__":
    main()