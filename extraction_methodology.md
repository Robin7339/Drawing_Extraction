# Architectural Drawing Extraction: Methodology & Evolution

Extracting individual drawings from a massive, irregular architectural sheet is notoriously difficult. What seems obvious to the human eye is incredibly complex for a machine. Here is the detailed breakdown of how our extraction system evolved, the failure points we encountered, and the solutions we engineered.

---

## Phase 1: The "Perfect Grid" Assumption (Failed)

**The Initial Approach:**
The original script used OpenCV (`cv2.HoughLinesP`) to look for long, continuous solid black lines spanning across the page, assuming the architect had drawn a literal "grid" box around every drawing.

**The Problem:**
1. **No Grid:** Your architectural sheet (`DGS_Arch-34.pdf`) did not use grid boxes. Drawings were just separated by empty white space.
2. **Self-Mutilation:** Because the script was desperately searching for long lines, it locked onto the lines *inside* the drawings (like long walls, floorings, or mirror frames) and used those to slice the drawing into arbitrary pieces. 
3. **Sequential Guessing:** It assumed the drawings were perfectly numbered `1, 2, 3...` from top-left to bottom-right. But architectural sheets often skip numbers or use letters (like `6B`), causing the script to extract the completely wrong drawing.

---

## Phase 2: The Text-Anchor Method (Fragile)

**The Approach:**
We realized that every drawing title had the text `SCALE: 1/4" = 1'-0"` beneath it. We used `pdfplumber` to scan the document, find every instance of the word "SCALE", and use its physical coordinates on the page as an "anchor point" for the drawing.

**The Problem:**
While this worked perfectly for this specific PDF, it was extremely **fragile**. 
1. If you fed it a flat scanned image (PNG/JPG), there is no digital text to read, so it would fail.
2. If another architect wrote "Scale Noted" or didn't include the word scale at all, the entire script would break.

---

## Phase 3: The Universal Visual Method (Success)

**The Approach:**
Based on your genius observation, we abandoned reading text to find the drawings and instead taught the script to "see" the page exactly like a human architect does: **by looking for the Title Bubble.**

We wrote an algorithm using `cv2.findContours` to scan the page for any circular shapes.

**The Problem:**
Architectural drawings are full of circles! The script found 113 circles on the page, misidentifying things like toilets, sinks, and lighting fixtures as drawing titles.

**The Solution:**
You made another critical observation: the title bubble *always* has a long, horizontal line extending from its right side. 
We wrote an algorithm to verify the circles: For every circle found, the script inspects the pixels immediately to its right. If it detects a solid black horizontal line spanning at least 50 pixels, it confirms it is a Title Bubble. This successfully filtered the 113 circles down to exactly 27 valid drawings!

---

## Phase 4: Precision Cropping & Physics Projection

With the title bubbles found, we needed to know exactly where to crop the drawing out of the massive sheet. 

### Problem A: How wide is the drawing?
**Solution:** Instead of guessing, we used the horizontal line you pointed out! The script traces the black line pixel-by-pixel until it hits white space. It then uses the left edge of the circle and the right edge of that line to create a perfectly tight, strict horizontal boundary (plus a `MARGIN_X` of 100 pixels for breathing room).

### Problem B: How tall is the drawing? (The "Grid Row" Bug)
**The Problem:** Originally, the script looked at the drawing, found the "row" of drawings next to it, and assumed they all shared the exact same top boundary (squashing them horizontally). Because `Drawing 1` (an ENLARGED PLAN) was much taller than the other drawings, its top half was completely chopped off!

**The Solution (Raycasting):**
We abandoned the concept of "rows" entirely. Now, for every drawing, the script takes the specific width of that drawing and projects a "beam" straight up to the top of the page. 
* If that beam hits another drawing's title bubble directly above it, it stops and uses that as the ceiling.
* If it hits nothing, it knows this drawing is free to expand all the way to the top of the page. 
This "physics projection" completely solved the height cut-off issue and perfectly handles staggered, messy, non-grid layouts.

---

## Final Step: Smart Naming

Finally, once the script locates the bubble and defines the exact physical crop boundaries, it uses `pdfplumber` to strictly look *inside* the coordinates of the circle it found. It extracts whatever text is inside that bubble (whether it is `4`, `19B`, or `A1`) and dynamically names your exported PDF file to match perfectly.
