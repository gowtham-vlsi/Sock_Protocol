# Anti-Disappearing Sock Protocol

An AI-powered laundry sorting and verification prototype that matches live clothing scans against registered hostel laundry bags in real time, preventing mixed-up or lost garments.

## How It Works
1. **Background Removal (`rembg`)**: Strips out table/bedsheet backgrounds so matching focuses only on the garment.
2. **Garment Classification (CLIP zero-shot)**: Identifies whether the item is a *Shirt / T-Shirt*, *Pant / Trousers*, *Socks*, *Towel / Bedsheet*, or *Other*.
3. **Fold-Invariant Matching (DINOv2 + HSV Colour)**: Compares fine-grained fabric texture, weave, and colour against items of the same category in the active bag vs. other bags.
4. **Live Sync Dashboard**: Pushes scan results (`MATCH VERIFIED`, `MISMATCH`, `LOW CONFIDENCE`, or `UNKNOWN ITEM`) to Firebase Realtime Database and displays them on a live web dashboard.

## Project Structure
```text
Sock_protocol/
├── Bags/                  # Reference garment photos organized by Bag ID (e.g., BAG-12/, BAG-27/)
├── test_matcher.py        # Live camera scanner + AI matching pipeline + Firebase sync
├── dashboard.html         # Real-time sorting dashboard (HTML/CSS/JS)
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes serviceAccountKey.json and local temp files
└── README.md