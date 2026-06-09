import cv2
import numpy as np
import fitz
import sys

pdf_path = "DGS_Arch-34.pdf"
print(f"Opening {pdf_path}...")

# 1. Render PDF to Image
doc = fitz.open(pdf_path)
page = doc[0]
mat = fitz.Matrix(200 / 72, 200 / 72)
pix = page.get_pixmap(matrix=mat, alpha=False)
img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
doc.close()

print("Detecting circles...")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
inv = cv2.bitwise_not(gray)
_, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY)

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
        dist = np.sqrt((cx - ux)**2 + (cy - uy)**2)
        if dist < 20: 
            is_duplicate = True
            break
    if not is_duplicate:
        unique_circles.append(c)

print(f"Initially found {len(unique_circles)} circles.")

# 2. Filter circles that have a long horizontal line to the right of them
title_bubbles = []
for (cx, cy, r) in unique_circles:
    # Look at a region strictly to the right of the circle
    # Height: from top of circle to bottom of circle
    # Width: extending 150 pixels to the right
    x_start = cx + r + 5
    x_end = x_start + 150
    y_start = max(0, cy - r)
    y_end = min(thresh.shape[0], cy + r)
    
    if x_end > thresh.shape[1]:
        continue
        
    roi = thresh[y_start:y_end, x_start:x_end]
    
    # A solid horizontal line will have almost all white pixels in a single row
    # The ROI width is 150. If a row has > 100 white pixels, it's a solid line!
    row_sums = np.sum(roi / 255, axis=1) # dividing by 255 so max is 150
    
    if np.max(row_sums) > 100:
        title_bubbles.append((cx, cy, r))

print(f"Filtered down to {len(title_bubbles)} title bubbles with lines!")

debug_img = img.copy()
for i, (cx, cy, r) in enumerate(title_bubbles):
    # Draw the circle in green to show it passed
    cv2.circle(debug_img, (cx, cy), r, (0, 255, 0), 4)
    cv2.putText(debug_img, str(i+1), (cx - 15, cy + 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
    
    # Draw the area we checked for the line in faint blue
    cv2.rectangle(debug_img, (cx + r + 5, cy - r), (cx + r + 155, cy + r), (255, 0, 0), 2)

cv2.imwrite("output/title_bubbles_debug.png", debug_img)
print("Saved visualization to output/title_bubbles_debug.png")
