import pdfplumber
import sys

pdf_path = "DGS_Arch-34.pdf"
print(f"Opening {pdf_path}...")

with pdfplumber.open(pdf_path) as pdf:
    page = pdf.pages[0]
    words = page.extract_words()
    
    # Find all words that contain "SCALE"
    scale_words = [w for w in words if "SCALE" in w["text"].upper()]
    
    print(f"Found {len(scale_words)} words containing 'SCALE'")
    
    # We want to group words that are on the same line to read the full title
    # Let's just print the y-coordinates of the scales to see if there are 24 of them!
    for w in scale_words:
        print(f"Text: {w['text']:<15} | Top: {w['top']:.2f} | Left: {w['x0']:.2f}")

