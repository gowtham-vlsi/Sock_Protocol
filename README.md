# Anti-Disappearing Sock Protocol

An AI-powered laundry sorting and verification system that matches live clothing scans against registered hostel laundry bags in real time—eliminating mix-ups, missing garments, and manual sorting errors.

---

## The Problem
In high-volume hostel and commercial laundries, clothes from dozens of students are washed together and sorted back by hand. Manual visual sorting fails because:
- **Identical patterns & colours** get placed into the wrong bag.
- **No verification trail** exists—when a shirt or sock goes missing, neither staff nor students can prove where it went.
- **Garment folding** breaks basic image matching because a folded shirt has a completely different silhouette from a flat one.

## Our Solution
The **Anti-Disappearing Sock Protocol** replaces guesswork with a fast, camera-based verification checkpoint. Staff scan an active laundry bag (`BAG-12`, `BAG-27`, etc.), hold each garment under the camera, and get an instant colour-coded verdict on a live web dashboard:
- **Green — `MATCH VERIFIED`:** Garment belongs to the active bag and clearly outscores all other bags.
- **Red — `MISMATCH! Belongs to BAG-XX`:** Garment belongs to a different registered bag—alerts staff immediately before it gets packed.
- **Amber — `LOW CONFIDENCE - STAFF REVIEW`:** Possible match; flagged for a quick human check.
- **Grey — `UNKNOWN ITEM - MANUAL CHECK`:** Garment does not closely match any registered bag.

---

## Why This Pipeline Works (Engineering Decisions)
A naive single-model approach (plain CLIP cosine similarity) fails in real life because **table/bedsheet backgrounds** and **folded vs. unfolded shapes** cause false positives. Our **two-stage, background-free pipeline** solves both issues:

1. **Background Removal (`rembg` / U²-Net)**
   Strips away the desk, floor, or bedsheet before any AI model sees the frame, compositing the isolated cloth onto a neutral grey canvas. This prevents unrelated shirts from matching simply because they share the same background.
2. **Stage 1 — Garment Category Classification (CLIP Zero-Shot)**
   Uses CLIP (`ViT-B-32`) strictly for what it excels at: coarse semantic classification (*Shirt / T-Shirt*, *Pant / Trousers*, *Socks*, *Towel / Bedsheet*, *Other*). Filtering the search pool by category immediately eliminates cross-type errors (e.g., a pant matching a shirt).
3. **Stage 2 — Fold-Invariant Matching (DINOv2 + HSV Colour Histogram)**
   - **DINOv2 (`vit_small_patch14_dinov2.lvd142m`)** encodes local $14 \times 14$ image patches—capturing fabric weave, stripes, checks, prints, and textures that stay identical whether the garment is folded or laid flat.
   - **HSV Colour Histogram** (Hue & Saturation only, ignoring brightness `V`) makes colour verification robust against indoor lighting and shadow changes.
   - **Weighted Scoring & Margin Check:** Final similarity blends **75% DINOv2 texture + 25% HSV colour**. A match is only verified when the active bag clears the confidence threshold *and* beats every other bag by a minimum margin (`>= 8.0%`).

---

## System Architecture

```text
[Live Mobile Camera (IP Webcam)]
               │
               ▼
   [Python OpenCV Capture]
   (SPACE: Scan | B: Switch Bag)
               │
               ▼
   [rembg Background Removal]
               │
       ┌───────┴───────┐
       ▼               ▼
 [CLIP Zero-Shot]  [DINOv2 + HSV]
  Garment Type     Fold-Invariant
 (Shirt/Pant/...)  Texture + Colour
       └───────┬───────┘
               ▼
 [Same-Category Margin Matcher]
 (Active Bag vs. All Other Bags)
               │
               ▼
 [Firebase Realtime Database]
 (/laundry/last_scan & /history)
               │
               ▼
 [Live Web Dashboard (dashboard.html)]
