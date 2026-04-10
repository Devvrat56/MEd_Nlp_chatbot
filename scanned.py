import os
from pdf2image import convert_from_path
from PIL import Image

# INPUT FOLDER (your PDFs)
input_folder = "Blood_cancer_pdfs"

# OUTPUT FOLDER (scanned PDFs)
output_folder = "scanned_pdfs"
os.makedirs(output_folder, exist_ok=True)

def convert_to_scanned(pdf_path, output_path):
    print(f"Processing: {pdf_path}")

    # Convert PDF to images
    images = convert_from_path(pdf_path, dpi=300)

    processed_images = []

    for img in images:
        # Convert to grayscale (optional, makes it more "scanned-like")
        img = img.convert("L")

        # Optional: add slight blur/noise for realism
        # img = img.filter(ImageFilter.GaussianBlur(0.5))

        processed_images.append(img)

    # Save as scanned PDF
    processed_images[0].save(
        output_path,
        save_all=True,
        append_images=processed_images[1:]
    )

    print(f"Saved: {output_path}")


# LOOP THROUGH ALL PDFs
for file in os.listdir(input_folder):
    if file.endswith(".pdf"):
        input_path = os.path.join(input_folder, file)
        output_path = os.path.join(output_folder, f"scanned_{file}")

        convert_to_scanned(input_path, output_path)

print("✅ All PDFs converted to scanned format!")