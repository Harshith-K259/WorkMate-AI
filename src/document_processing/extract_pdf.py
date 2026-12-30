
from pathlib import Path
import pymupdf

# Step 1: Define PDF location
pdf_path = Path("data/raw/employee_handbook.pdf")

# Step 2: Define output location
output_path = Path("data/processed/employee_handbook.txt")

# Step 3: Open the PDF
document = pymupdf.open(pdf_path)

# Step 4: Store extracted text
all_text = []

# Step 5: Extract text page by page
for page_number, page in enumerate(document, start=1):

    page_text = page.get_text()

    # Clean unnecessary whitespace
    page_text = page_text.strip()

    if page_text:
        all_text.append(
            f"\n--- Page {page_number} ---\n{page_text}"
        )

# Step 6: Close the PDF
document.close()

# Step 7: Combine all page text
final_text = "\n".join(all_text)

# Step 8: Create output folder if needed
output_path.parent.mkdir(parents=True, exist_ok=True)

# Step 9: Save extracted text
output_path.write_text(final_text, encoding="utf-8")

# Step 10: Display results
print("PDF extraction completed!")
print("Pages processed:", len(all_text))
print("Total characters:", len(final_text))
print("Saved to:", output_path)
