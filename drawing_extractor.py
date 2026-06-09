"""
Drawing Extractor — Architectural Sheet
========================================
Usage:
    python drawing_extractor.py <pdf_path> <drawing_number> [page_number]

Examples:
    python drawing_extractor.py sheet.pdf 4
    python drawing_extractor.py sheet.pdf 6B 2     # page 2, drawing 6B

Output:
    - drawing_<N>.pdf       → cropped drawing PDF
    - title_<N>.png         → cropped title strip
    - Console prints the extracted title text
"""

import sys
import os
import cv2
import numpy as np
import fitz                  # PyMuPDF
import pdfplumber

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DPI            = 200          # render resolution — higher = sharper crop
TITLE_HEIGHT   = 50           # px height of title strip below each drawing
MARGIN_X       = 100          # px padding on the left and right sides of the crop
OUTPUT_DIR     = "output"     # folder to save results
# ─────────────────────────────────────────────


def render_page_to_image(pdf_path: str, page_index: int, dpi: int) -> np.ndarray:
    """Render a PDF page to a numpy image array using PyMuPDF."""
    doc = fitz.open(pdf_path)
    if page_index >= len(doc):
        raise ValueError(f"PDF has {len(doc)} page(s). Page index {page_index} is out of range.")
    page = doc[page_index]
    mat  = fitz.Matrix(dpi / 72, dpi / 72)   # 72 = PDF base DPI
    pix  = page.get_pixmap(matrix=mat, alpha=False)
    img  = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    img  = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    doc.close()
    return img


def find_regions_visually(pdf_path: str, page_index: int, img: np.ndarray) -> dict:
    """
    Find all drawings by visually locating the circle + line title bubbles.
    Uses OpenCV contour detection, line checks, and pdfplumber for OCR inside the bubble.
    Returns: { drawing_id_str: ((x0_px, y0_px, x1_px, y1_px), title_string) }
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY)

    # 1. Find all circular contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found_circles = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h
        if 0.85 <= aspect_ratio <= 1.15:
            if 40 <= w <= 150: # Circle size check
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                if abs((w/2) - radius) < 10:
                    found_circles.append((int(cx), int(cy), int(radius)))

    # Remove duplicates
    unique_circles = []
    for c in found_circles:
        cx, cy, r = c
        is_duplicate = False
        for uc in unique_circles:
            ux, uy, ur = uc
            if np.sqrt((cx - ux)**2 + (cy - uy)**2) < 20: 
                is_duplicate = True
                break
        if not is_duplicate:
            unique_circles.append(c)

    # 2. Filter circles that have a long horizontal line to the right
    title_bubbles = []
    for (cx, cy, r) in unique_circles:
        x_start = cx + r + 5
        x_end = x_start + 150
        y_start = max(0, cy - r)
        y_end = min(thresh.shape[0], cy + r)
        
        if x_end > thresh.shape[1]:
            continue
            
        roi = thresh[y_start:y_end, x_start:x_end]
        row_sums = np.sum(roi / 255, axis=1) 
        max_val = np.max(row_sums)
        
        if max_val > 100:
            # It's a title bubble! Find the exact Y coordinate of the line
            line_y_offset = np.argmax(row_sums)
            exact_y = y_start + line_y_offset
            
            # Trace the line to the right until it breaks
            line_end_x = x_start
            empty_count = 0
            for x in range(x_start, thresh.shape[1]):
                # Check a tight 5-pixel tall window to allow for slight slants
                window_top = max(0, exact_y - 2)
                window_bottom = min(thresh.shape[0], exact_y + 3)
                
                if np.sum(thresh[window_top:window_bottom, x]) > 0:
                    line_end_x = x
                    empty_count = 0
                else:
                    empty_count += 1
                    if empty_count > 30: # 30px gap means the line ended
                        break
                        
            title_bubbles.append({
                "cx": cx, "cy": cy, "r": r, 
                "line_end_x": line_end_x
            })

    # Filter out fake title bubbles (like room tags or keynotes) 
    # True title lines are massive (usually > 1000 pixels). Fake ones are short.
    valid_title_bubbles = []
    for b in title_bubbles:
        if (b['line_end_x'] - b['cx']) > 500:
            valid_title_bubbles.append(b)
            
    title_bubbles = valid_title_bubbles

    if not title_bubbles:
        print("❌ Could not find any title bubbles with lines.")
        return {}

    # 3. Read the drawing numbers inside the circles and titles above the line
    img_h, img_w = img.shape[:2]
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[page_index]
        pw, ph = page.width, page.height
        scale_x = img_w / pw
        scale_y = img_h / ph

        for bubble in title_bubbles:
            cx, cy, r = bubble["cx"], bubble["cy"], bubble["r"]
            
            # Extract number inside the bubble
            pt_x0 = max(0, (cx - r - 5) / scale_x)
            pt_y0 = max(0, (cy - r - 5) / scale_y)
            pt_x1 = min(pw, (cx + r + 5) / scale_x)
            pt_y1 = min(ph, (cy + r + 5) / scale_y)
            
            try:
                cropped = page.crop((pt_x0, pt_y0, pt_x1, pt_y1))
                num_text = cropped.extract_text() or ""
                bubble["num"] = num_text.strip().replace("\n", "")
            except Exception:
                bubble["num"] = ""
            
            # Extract title text above the line
            pt_title_x0 = (cx + r) / scale_x
            pt_title_y0 = max(0, (cy - r - 100) / scale_y)
            pt_title_x1 = min(pw, bubble['line_end_x'] / scale_x)
            pt_title_y1 = max(0, cy / scale_y)
            
            if pt_title_x1 <= pt_title_x0: pt_title_x1 = pt_title_x0 + 10
            if pt_title_y1 <= pt_title_y0: pt_title_y1 = pt_title_y0 + 10
            
            try:
                cropped_title = page.crop((pt_title_x0, pt_title_y0, pt_title_x1, pt_title_y1))
                title_text = cropped_title.extract_text() or ""
                bubble["title"] = title_text.strip().replace("\n", " ")
            except Exception:
                bubble["title"] = ""

    # Filter out fake title bubbles (like column grids or room tags)
    # Column grids are circles with horizontal lines, but they do NOT have 
    # a long title string written above the line!
    valid_title_bubbles = []
    for b in title_bubbles:
        if (b['line_end_x'] - b['cx']) > 500:
            # Must have actual title text (e.g. "ENLARGED PLAN")
            if len(b["title"].strip()) >= 3:
                valid_title_bubbles.append(b)
                
    title_bubbles = valid_title_bubbles

    if not title_bubbles:
        print("❌ Could not find any valid title bubbles.")
        return {}

    # 4. Compute strict boundaries based on bubbles and physics projection
    for b in title_bubbles:
        # Left edge is the left side of the circle (with MARGIN_X padding)
        b['left'] = max(0, b['cx'] - b['r'] - MARGIN_X)
        
        # Right edge is the exact end of the traced line (with MARGIN_X padding)
        b['right'] = min(img_w, b['line_end_x'] + MARGIN_X)
        
        # Bottom edge is just below the title line
        b['bottom'] = b['cy'] + 50

    for b in title_bubbles:
        # Find all bubbles strictly above this one
        bubbles_above = [ob for ob in title_bubbles if ob['cy'] < b['cy'] - 100]
        
        # Filter for bubbles directly above us
        overlapping_above = []
        for ob in bubbles_above:
            # Raycast a single vertical beam straight up from the center of our title bubble.
            # If it hits the horizontal span of a drawing above us, that is our ceiling!
            if ob['left'] <= b['cx'] <= ob['right']:
                overlapping_above.append(ob)
                
        if overlapping_above:
            # The top boundary is dictated by the LOWEST bubble among those directly above it
            lowest_above = max(overlapping_above, key=lambda ob: ob['cy'])
            b['top'] = lowest_above['cy'] + 50
        else:
            # No drawing directly above it! It gets to expand to the top of the page
            b['top'] = 0

    # 5. Build regions dict
    regions = {}
    for i, b in enumerate(title_bubbles):
        d_num = b["num"] if b["num"] else f"bubble_{i}"
        regions[d_num] = ((b['left'], b['top'], b['right'], b['bottom']), b["title"])

    return regions


def extract_drawing(pdf_path: str, drawing_id: str, page_index: int = 0):
    """
    Main function — renders the page, visually parses title bubbles,
    crops the requested drawing and its title, saves as PDF and image.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n📄  Loading: {pdf_path}  |  Page: {page_index + 1}  |  Drawing ID: {drawing_id}")

    # 1. Render PDF page → image
    print("   Rendering page...")
    img = render_page_to_image(pdf_path, page_index, DPI)

    # 2. Detect drawings visually
    print("   Locating drawings via visual circles & lines...")
    regions = find_regions_visually(pdf_path, page_index, img)
    print(f"   Total drawings detected: {len(regions)}")
    
    if drawing_id not in regions:
        print(f"\n❌  Drawing '{drawing_id}' not found. Available: {list(regions.keys())}")
        sys.exit(1)

    bbox_px, title_text = regions[drawing_id]
    x0, y0, x1, y1 = bbox_px
    print(f"   Region '{drawing_id}' → pixels: ({x0},{y0}) → ({x1},{y1})")

    # 3. Crop the full drawing region and save as PDF
    src_doc = fitz.open(pdf_path)
    src_page = src_doc[page_index]
    
    img_h, img_w = img.shape[:2]
    pdf_rect = src_page.rect
    scale_x = pdf_rect.width / img_w
    scale_y = pdf_rect.height / img_h
    
    crop_rect = fitz.Rect(x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y)
    
    out_doc = fitz.open()
    out_doc.insert_pdf(src_doc, from_page=page_index, to_page=page_index)
    out_page = out_doc[0]
    out_page.set_cropbox(crop_rect)
    
    drawing_pdf_path = os.path.join(OUTPUT_DIR, f"drawing_{drawing_id}.pdf")
    out_doc.save(drawing_pdf_path)
    out_doc.close()
    src_doc.close()
    print(f"   ✅  Drawing saved → {drawing_pdf_path}")

    # 4. Extract title from the CROPPED region — the title is always at the bottom
    print("   Extracting title from cropped region...")
    title_text = "(Could not extract title)"
    try:
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[page_index]
            # The title strip is the bottom 150 pts of the cropped region
            title_strip_height = 150  # PDF points
            title_crop_box = (
                x0 * scale_x,
                max(y0 * scale_y, y1 * scale_y - title_strip_height),
                x1 * scale_x,
                y1 * scale_y
            )
            cropped_title_page = page.crop(title_crop_box)
            extracted = cropped_title_page.extract_text()
            if extracted and extracted.strip():
                title_text = extracted.strip()
    except Exception as e:
        print(f"   ⚠️  Title extraction failed: {e}")

    # 5. Crop just the title strip (as image for reference)
    title_y0 = max(y0, y1 - int(TITLE_HEIGHT * 1.5))
    title_crop = img[title_y0:y1, x0:x1]
    title_path = os.path.join(OUTPUT_DIR, f"title_{drawing_id}.png")
    cv2.imwrite(title_path, title_crop)
    print(f"   ✅  Title strip saved → {title_path}")

    # 6. Print result
    print(f"\n{'─'*50}")
    print(f"  Drawing Number : {drawing_id}")
    print(f"  Title          : {title_text}")
    print(f"  Drawing PDF    : {drawing_pdf_path}")
    print(f"  Title Image    : {title_path}")
    print(f"{'─'*50}\n")

    return {
        "drawing_number": drawing_id,
        "title":          title_text,
        "drawing_path":   drawing_pdf_path,
        "title_path":     title_path,
        "region_px":      (x0, y0, x1, y1),
    }

# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    pdf_path       = sys.argv[1]
    drawing_id     = sys.argv[2]   # Keep as string to support "6B"
    page_num       = int(sys.argv[3]) - 1 if len(sys.argv) > 3 else 0

    extract_drawing(pdf_path, drawing_id, page_num)
