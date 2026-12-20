import os
import time
import cv2
import torch
import numpy as np
from PIL import Image
import open_clip
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from rembg import remove
import firebase_admin
from firebase_admin import credentials, db

# ==========================================
# CONFIGURATION
# ==========================================
PHONE_CAMERA_URL = "http://172.19.4.131:8080/video"  # Update to your current IP Webcam URL
FIREBASE_DB_URL = "https://sock-protocol-default-rtdb.asia-southeast1.firebasedatabase.app/"           # Paste your Firebase Realtime Database URL
BAGS_FOLDER = "Bags"

# 1. Initialize Firebase
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_DB_URL})
last_scan_ref = db.reference("laundry/last_scan")
history_ref = db.reference("laundry/history")

# 2. Load Models: CLIP (Category) + DINOv2 (Fine-grained texture/pattern)
print("Loading AI models (CLIP + DINOv2)... please wait.")
device = "cuda" if torch.cuda.is_available() else "cpu"

# CLIP strictly for coarse garment-type classification
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k"
)
clip_model = clip_model.to(device).eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

CATEGORY_PROMPTS = [
    ("Shirt / T-Shirt", "a photo of a shirt or t-shirt"),
    ("Pant / Trousers", "a photo of pants, jeans, or trousers"),
    ("Socks", "a photo of socks"),
    ("Towel / Bedsheet", "a photo of a towel or bedsheet"),
    ("Other", "a photo of other clothing or fabric"),
]
text_tokens = tokenizer([p[1] for p in CATEGORY_PROMPTS]).to(device)
with torch.no_grad():
    text_features = clip_model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# DINOv2 for fold-invariant fabric, weave, and print matching
dino_model = timm.create_model(
    "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0
).to(device).eval()
dino_config = resolve_data_config({}, model=dino_model)
dino_transform = create_transform(**dino_config)

# 3. Feature Extraction Helpers
def remove_bg(pil_img):
    """Removes table/bedsheet background so matching focuses strictly on the cloth."""
    rgba = remove(pil_img.convert("RGB"))
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    # Composite onto a clean neutral grey background for stable embeddings
    bg = np.full((arr.shape[0], arr.shape[1], 3), 128, dtype=np.uint8)
    mask = alpha[:, :, None] / 255.0
    rgb = (arr[:, :, :3] * mask + bg * (1.0 - mask)).astype(np.uint8)
    return Image.fromarray(rgb), alpha

def classify_garment(clean_pil_img):
    """Uses CLIP zero-shot to identify Shirt / Pant / Socks / etc."""
    img_t = clip_preprocess(clean_pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        img_feat = clip_model.encode_image(img_t)
        img_feat /= img_feat.norm(dim=-1, keepdim=True)
        probs = (100.0 * img_feat @ text_features.T).softmax(dim=-1)[0]
    best_idx = int(torch.argmax(probs).item())
    return CATEGORY_PROMPTS[best_idx][0], round(float(probs[best_idx].item()) * 100, 1)

def get_dino_embedding(clean_pil_img):
    """Extracts fold-invariant patch/texture embedding using DINOv2."""
    img_t = dino_transform(clean_pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = dino_model(img_t)
        feat /= feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()

def get_hsv_histogram(clean_pil_img, alpha_mask):
    """Extracts Hue + Saturation histogram (ignores brightness/shadows) on the cloth only."""
    bgr = cv2.cvtColor(np.array(clean_pil_img), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (alpha_mask > 128).astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1], mask, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist

def compute_similarity(q_dino, q_hist, ref):
    """Blends DINOv2 texture score (75%) + HSV colour score (25%)."""
    dino_sim = float(np.dot(q_dino, ref["dino"]))
    # Normalize DINOv2 cosine similarity safely to 0-1
    dino_sim = max(0.0, min(1.0, dino_sim))
    color_sim = float(cv2.compareHist(q_hist, ref["hist"], cv2.HISTCMP_CORREL))
    color_sim = max(0.0, min(1.0, color_sim))
    return round((0.75 * dino_sim + 0.25 * color_sim) * 100, 1)

# 4. Build Reference Database from Bags/
database = []
if not os.path.isdir(BAGS_FOLDER):
    print(f"Error: '{BAGS_FOLDER}' folder not found!")
    exit()

print("\nIndexing reference clothes (stripping backgrounds)...")
for bag_id in os.listdir(BAGS_FOLDER):
    bag_path = os.path.join(BAGS_FOLDER, bag_id)
    if not os.path.isdir(bag_path):
        continue
    for filename in os.listdir(bag_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            full_path = os.path.join(bag_path, filename)
            raw = Image.open(full_path)
            clean_img, alpha = remove_bg(raw)
            g_type, _ = classify_garment(clean_img)
            database.append({
                "bag_id": bag_id,
                "item": filename,
                "category": g_type,
                "dino": get_dino_embedding(clean_img),
                "hist": get_hsv_histogram(clean_img, alpha),
            })
            print(f"  Indexed {bag_id} / {filename} -> [{g_type}]")

print(f"Loaded {len(database)} items into database.")

def push_to_firebase(active_bag, predicted_bag, item, category, confidence, status, level):
    payload = {
        "active_bag": active_bag,
        "predicted_bag": predicted_bag,
        "item": item,
        "category": category,
        "confidence": confidence,
        "status": status,
        "level": level,
        "timestamp": time.strftime("%H:%M:%S"),
    }
    last_scan_ref.set(payload)
    history_ref.push(payload)

# 5. Two-Stage Check: Category -> Same-Category Fold-Invariant Match
def check_item(query_path, scanned_bag_id):
    raw = Image.open(query_path)
    clean_img, alpha = remove_bg(raw)
    garment_type, cat_conf = classify_garment(clean_img)
    q_dino = get_dino_embedding(clean_img)
    q_hist = get_hsv_histogram(clean_img, alpha)

    # Filter database by detected garment category when possible
    same_cat = [x for x in database if x["category"] == garment_type]
    pool = same_cat if len(same_cat) > 0 else database

    active_items = [x for x in pool if x["bag_id"] == scanned_bag_id]
    other_items = [x for x in pool if x["bag_id"] != scanned_bag_id]

    best_in_bag = max(active_items, key=lambda x: compute_similarity(q_dino, q_hist, x)) if active_items else None
    bag_score = compute_similarity(q_dino, q_hist, best_in_bag) if best_in_bag else 0.0

    best_other = max(other_items, key=lambda x: compute_similarity(q_dino, q_hist, x)) if other_items else None
    other_score = compute_similarity(q_dino, q_hist, best_other) if best_other else 0.0

    print(f"Type: {garment_type} ({cat_conf}%)")
    print(f"[{scanned_bag_id}: {bag_score}% ({best_in_bag['item'] if best_in_bag else 'None'})] vs "
          f"[Other ({best_other['bag_id'] if best_other else 'None'}): {other_score}%]")

    # 1. Verified Match: High score + clearly beats other bags
    if best_in_bag and bag_score >= 65.0 and (bag_score - other_score >= 8.0):
        print(f"MATCH VERIFIED: {best_in_bag['item']} ({bag_score}%)")
        push_to_firebase(scanned_bag_id, scanned_bag_id, best_in_bag["item"], garment_type, bag_score, "MATCH VERIFIED", "match")
        return

    # 2. Cross-Bag Mismatch: Another bag clearly wins
    if best_other and other_score > bag_score and other_score >= 60.0 and (other_score - bag_score >= 8.0):
        msg = f"MISMATCH! Belongs to {best_other['bag_id']}"
        print(f"{msg} / {best_other['item']} ({other_score}%)")
        push_to_firebase(scanned_bag_id, best_other["bag_id"], best_other["item"], garment_type, other_score, msg, "mismatch")
        return

    # 3. Uncertain or Unknown
    top_score = max(bag_score, other_score)
    if top_score >= 48.0:
        msg = "LOW CONFIDENCE - STAFF REVIEW"
        level = "review"
    else:
        msg = "UNKNOWN ITEM - MANUAL CHECK"
        level = "unknown"

    print(f"{msg} ({top_score}%)")
    push_to_firebase(
        scanned_bag_id,
        scanned_bag_id,
        best_in_bag["item"] if best_in_bag else "—",
        garment_type,
        top_score,
        msg,
        level
    )

# 6. Live Mobile Camera Loop
active_bag_id = input("\nEnter Bag ID to scan (e.g., BAG-12 or BAG-27): ").strip()
cap = cv2.VideoCapture(PHONE_CAMERA_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not connect to IP Webcam.")
    exit()

print(f"\nLive Scanner Ready for {active_bag_id}! [SPACE] = Scan | [B] = Switch Bag | [Q] = Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = cv2.resize(frame, (800, 600))
    cv2.putText(display_frame, f"Active Bag: {active_bag_id} | SPACE: Scan | B: Switch Bag | Q: Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imshow("Anti-Disappearing Sock Protocol", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        cv2.imwrite("live_scan.jpg", frame)
        print("\n--- Analysing item (removing background + classifying)... ---")
        check_item("live_scan.jpg", scanned_bag_id=active_bag_id)
    elif key == ord("b"):
        active_bag_id = input("\nEnter new Bag ID: ").strip()
        print(f"Switched active bag to: {active_bag_id}")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()