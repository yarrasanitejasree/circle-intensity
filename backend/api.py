from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from typing import List, Dict
import os, json, uuid
import cv2
import numpy as np

print("Backend started")

# ---------------- APP ----------------
app = FastAPI()

# ---------------- CORS ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- CONSTANTS ----------------
UPLOAD_DIR = "uploads"
DATA_FILE = "image_data.json"

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------- MODELS ----------------
class Circle(BaseModel):
    x: float
    y: float
    r: float
    diameter_nm: float | None = None
    viability: str = "review"
    intensity: Dict | None = None

    model_config = ConfigDict(extra="ignore")

# ---------------- HELPERS ----------------
def load_data() -> Dict:
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r") as f:
        return json.load(f)

def save_data(data: Dict):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)

# ---------------- INTENSITY LOGIC ----------------
def compute_radial_intensity(img, x, y, r, samples=10):
    """
    Compute radial intensity from center to edge of circle.
    Returns a dictionary with center, edge, mean, and radial values.
    """
    h, w = img.shape
    cx, cy, r = int(x), int(y), int(r)

    values = []
    for i in range(samples + 1):
        rr = int((i / samples) * r)
        # Only sample along horizontal line from center to edge
        px = min(max(cx + rr, 0), w - 1)
        py = min(max(cy, 0), h - 1)
        values.append(int(img[py, px]))

    return {
        "center_intensity": values[0],
        "edge_intensity": values[-1],
        "mean_intensity": round(float(np.mean(values)), 2),
        "radial_intensity": values
    }

# ---------------- CV LOGIC ----------------
def detect_big_circles(image_path: str, top_n: int = 4):
    """
    Detect largest bright circles in the image and compute intensity.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []

    # Smooth image to reduce noise
    blur = cv2.GaussianBlur(img, (5, 5), 0)

    # Adaptive threshold to detect bright spots
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        3
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    circles = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < 2000 or area > 50000:
            continue

        (x, y), r = cv2.minEnclosingCircle(c)
        if r < 15 or r > 80:
            continue

        intensity = compute_radial_intensity(img, x, y, r)

        circles.append({
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "r": round(float(r), 2),
            "diameter_nm": round(float(r * 2), 2),
            "viability": "review",
            "intensity": intensity
        })

    # Keep only largest N circles
    circles = sorted(circles, key=lambda c: c["r"], reverse=True)[:top_n]

    return circles

# ---------------- STATIC FILES ----------------
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

# ---------------- HEALTH ----------------
@app.get("/health")
def health():
    return {"status": "ok"}

# ---------------- APIs ----------------

# ✅ MULTI IMAGE UPLOAD
@app.post("/upload-multiple-images/{user_id}")
async def upload_images(user_id: str, files: List[UploadFile] = File(...)):
    data = load_data()
    results = []

    if user_id not in data:
        data[user_id] = {}

    for file in files:
        image_id = str(uuid.uuid4())
        filename = f"{image_id}_{file.filename}"
        path = os.path.join(UPLOAD_DIR, filename)

        with open(path, "wb") as f:
            f.write(await file.read())

        boxes = detect_big_circles(path, top_n=4)

        data[user_id][image_id] = {
            "image_url": f"/uploads/{filename}",
            "boxes": boxes
        }

        results.append({
            "image_id": image_id,
            "image_url": f"/uploads/{filename}",
            "boxes": boxes
        })

    save_data(data)
    return results

# ✅ GET ALL IMAGES
@app.get("/images/{user_id}")
def get_user_images(user_id: str):
    data = load_data()
    return data.get(user_id, {})

# ✅ GET SINGLE IMAGE
@app.get("/images/{user_id}/{image_id}")
def get_image(user_id: str, image_id: str):
    data = load_data()
    return data.get(user_id, {}).get(image_id, {"error": "Image not found"})

# ✅ UPDATE CIRCLES (MANUAL REVIEW)
@app.post("/images/{user_id}/{image_id}/circles")
def update_circles(user_id: str, image_id: str, circles: List[Circle]):
    data = load_data()

    if user_id not in data or image_id not in data[user_id]:
        return {"error": "Image not found"}

    data[user_id][image_id]["boxes"] = [c.dict() for c in circles]
    save_data(data)

    return {"status": "success"}

# ✅ DELETE SINGLE IMAGE
@app.delete("/images/{user_id}/{image_id}")
def delete_image(user_id: str, image_id: str):
    data = load_data()

    if user_id not in data or image_id not in data[user_id]:
        return {"error": "Image not found"}

    image_url = data[user_id][image_id]["image_url"]
    file_path = image_url.replace("/uploads/", f"{UPLOAD_DIR}/")

    if os.path.exists(file_path):
        os.remove(file_path)

    del data[user_id][image_id]
    save_data(data)

    return {"status": "image deleted"}

# ✅ CLEAR ALL IMAGES
@app.delete("/clear-all-images")
def clear_all_images():
    if os.path.exists(UPLOAD_DIR):
        for file in os.listdir(UPLOAD_DIR):
            try:
                os.remove(os.path.join(UPLOAD_DIR, file))
            except:
                pass

    save_data({})
    return {"status": "all images deleted"}