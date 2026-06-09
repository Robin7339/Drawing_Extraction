import pdfplumber

pdf_path = "DGS_Arch-34.pdf"

with pdfplumber.open(pdf_path) as pdf:
    page = pdf.pages[0]
    words = page.extract_words()
    
    # Find all "SCALE:" markers
    scales = [w for w in words if "SCALE:" in w["text"]]
    
    # For each scale, crop a box just above it to read the title
    for s in scales[:5]:
        x0 = max(0, s['x0'] - 100)
        top = max(0, s['top'] - 40)
        x1 = min(page.width, s['x0'] + 300)
        bottom = s['top']
        
        crop_box = (x0, top, x1, bottom)
        cropped = page.crop(crop_box)
        title_text = cropped.extract_text()
        
        print(f"Scale at Y={s['top']:.1f} -> Extracted Title: {title_text!r}")
