import cv2
import numpy as np
import fitz  # PyMuPDF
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

# Threshold to get solid black lines, then find contours
# This is often more reliable than HoughCircles for architectural lines
inv = cv2.bitwise_not(gray)
_, thresh = cv2.threshold(inv, 50, 255, cv2.THRESH_BINARY)

contours, _ = cv2.findContours(thresh, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

found_circles = []
for contour in contours:
    # Get bounding box
    x, y, w, h = cv2.boundingRect(contour)
    
    # Check if the bounding box is roughly square
    aspect_ratio = float(w) / h
    if 0.85 <= aspect_ratio <= 1.15:
        # Check if the size is typical for a title circle at 200 DPI
        # A 1/2 inch circle at 200 DPI is 100 pixels wide
        if 40 <= w <= 150:
            # Check how "circular" the contour is (Area of contour / Area of enclosing circle)
            area = cv2.contourArea(contour)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            circle_area = np.pi * (radius ** 2)
            
            if circle_area > 0:
                circularity = area / circle_area
                # If it's a hollow drawn circle, the area of the contour itself is just the thickness of the line!
                # Wait, if we use RETR_LIST, the inside of the circle is its own contour.
                # Actually, a better check is the perimeter.
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity_shape = 4 * np.pi * (area / (perimeter * perimeter))
                    # A perfect filled circle has circularity_shape = 1
                    # Since it's a hollow outline, area will be small, so circularity_shape will be small.
                    
                    # Alternatively, if radius matches w/2 and h/2:
                    if abs((w/2) - radius) < 10:
                        found_circles.append((int(cx), int(cy), int(radius)))

# Remove duplicates (since a thick circle might have an inner and outer contour)
unique_circles = []
for c in found_circles:
    cx, cy, r = c
    is_duplicate = False
    for uc in unique_circles:
        ux, uy, ur = uc
        dist = np.sqrt((cx - ux)**2 + (cy - uy)**2)
        if dist < 20: # If centers are within 20px, it's a duplicate
            is_duplicate = True
            break
    if not is_duplicate:
        unique_circles.append(c)

print(f"Found {len(unique_circles)} circles!")

debug_img = img.copy()
for i, (cx, cy, r) in enumerate(unique_circles):
    # Draw the circle
    cv2.circle(debug_img, (cx, cy), r, (0, 0, 255), 4)
    cv2.putText(debug_img, str(i+1), (cx - 15, cy + 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

cv2.imwrite("output/circle_debug.png", debug_img)
print("Saved visualization to output/circle_debug.png")
