# =========================================================
# IMPORTS
# =========================================================

import os
import uuid
import io
import re
import datetime
import numpy as np
import tensorflow as tf
import keras 
import cv2
import joblib

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sqlalchemy.orm import Session

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

from PIL import Image

# Make sure you have models.py and database.py in your directory
from database import Base, engine, get_db
import models

# =========================================================
# DATABASE & FASTAPI INIT
# =========================================================

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="SafeSkin AI API - God Mode Ensemble",
    version="3.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# CONFIG & KNOWLEDGE BASE
# =========================================================

IMG_SIZE = 224

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_FOLDER = os.path.abspath(os.path.join(BASE_DIR, "generated_reports"))
os.makedirs(REPORT_FOLDER, exist_ok=True)

app.mount("/generated_reports", StaticFiles(directory=REPORT_FOLDER), name="generated_reports")

target_names = [
    'Actinic Keratosis', 'Basal Cell Carcinoma', 'Benign Keratosis', 
    'Dermatofibroma', 'Melanoma', 'Nevus', 'Vascular Lesion'
]

clinical_info = {
    0: {"cancer": "⚠️ PRE-CANCEROUS", "status": "High Monitoring Required"},
    1: {"cancer": "🚨 YES (CANCER)", "status": "Malignant"},
    2: {"cancer": "✅ NO (SAFE)", "status": "Benign"},
    3: {"cancer": "✅ NO (SAFE)", "status": "Benign"},
    4: {"cancer": "🚨 YES (HIGH-RISK CANCER)", "status": "Highly Malignant"},
    5: {"cancer": "✅ NO (SAFE)", "status": "Benign"},
    6: {"cancer": "✅ NO (SAFE)", "status": "Benign"}
}

# =========================================================
# GLOBAL MODEL VARIABLES
# =========================================================

model_dense = None
model_incep = None
model_gatekeeper = None
meta_model = None

# =========================================================
# MODEL LOAD
# =========================================================

@app.on_event("startup")
def load_models():
    global model_dense, model_incep, model_gatekeeper, meta_model

    dense_path = os.path.join(BASE_DIR, "densenet201_base.keras")
    incep_path = os.path.join(BASE_DIR, "inceptionv3_base.keras")
    gate_path = os.path.join(BASE_DIR, "gatekeeper_model.keras") 
    meta_path = os.path.join(BASE_DIR, "logistic_meta_model.pkl")

    print("🔄 Loading Gatekeeper (EfficientNetV2)...")
    model_gatekeeper = keras.models.load_model(gate_path, compile=False) 

    print("🔄 Loading DenseNet201...")
    model_dense = keras.models.load_model(dense_path, compile=False) 

    print("🔄 Loading InceptionV3...")
    model_incep = keras.models.load_model(incep_path, compile=False) 

    print("🔄 Loading Meta-Ensemble...")
    meta_model = joblib.load(meta_path)

    print("✅ All 4 Models loaded successfully!")

# =========================================================
# SMART PREPROCESS
# =========================================================

def preprocess_image(image: Image.Image):
    """Applies Center-Crop and CLAHE for the Deep Learning Ensemble"""
    img = np.array(image.convert("RGB"))
    
    # 1. Smart Center Crop
    h, w, _ = img.shape
    crop_size = int(min(h, w) * 0.8) 
    start_y = (h - crop_size) // 2
    start_x = (w - crop_size) // 2
    img_cropped = img[start_y:start_y+crop_size, start_x:start_x+crop_size]
    
    # 2. Resize
    img_resized = cv2.resize(img_cropped, (IMG_SIZE, IMG_SIZE))
    
    # 3. CLAHE (Contrast Enhancement)
    lab = cv2.cvtColor(img_resized, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_channel)
    limg = cv2.merge((cl, a, b))
    img_final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    # 4. Normalize (DenseNet/Inception still need this!)
    arr = np.array(img_final, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    
    return img_final, arr

def preprocess_gatekeeper(image: Image.Image):
    """Basic resize for EfficientNetV2 Gatekeeper (No CLAHE, No manual scaling)"""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    # EfficientNetV2 handles its own /255.0 scaling internally!
    arr = np.array(img, dtype=np.float32) 
    return np.expand_dims(arr, axis=0)

# =========================================================
# TARGETED GRADCAM (DECOUPLED & KERAS 3 SAFE)
# =========================================================

def make_gradcam_heatmap(img_array, full_model, pred_index):
    # 1. Dynamically find the nested base model (DenseNet or Inception)
    base_model = None
    for layer in full_model.layers:
        if isinstance(layer, keras.Model):
            base_model = layer
            break
            
    if base_model is None:
        raise ValueError("Could not find nested base model.")

    # 2. Wire up the classification head dynamically
    classifier_input = keras.Input(shape=base_model.output_shape[1:])
    
    gap = [l for l in full_model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D)][0](classifier_input)
    gmp = [l for l in full_model.layers if isinstance(l, keras.layers.GlobalMaxPooling2D)][0](classifier_input)
    concat_layer = [l for l in full_model.layers if isinstance(l, keras.layers.Concatenate)][0]
    
    x = concat_layer([gap, gmp])
    
    start_idx = full_model.layers.index(concat_layer) + 1
    for i in range(start_idx, len(full_model.layers)):
        x = full_model.layers[i](x)
        
    classifier_model = keras.Model(classifier_input, x)

    # 3. Gradient Tape (Safe Extraction)
    with tf.GradientTape() as tape:
        feature_map = base_model(img_array)
        tape.watch(feature_map)
        preds = classifier_model(feature_map)
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, feature_map)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    feature_map = feature_map[0]
    heatmap = feature_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

# =========================================================
# PREDICT ENDPOINT
# =========================================================

@app.post("/predict")
async def predict(
    patient_name: str = Form(...),
    age: int = Form(...),
    gender: str = Form(...),
    doctor_name: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    # 1. Validation
    if not re.match(r"^[A-Za-z ]+$", patient_name.strip()):
        raise HTTPException(400, "Invalid patient name")
    if not re.match(r"^[A-Za-z ]+$", doctor_name.strip()):
        raise HTTPException(400, "Invalid doctor name")
    if age < 1 or age > 120:
        raise HTTPException(400, "Invalid age")
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(400, "Invalid image format")

    contents = await file.read()
    try:
        with Image.open(io.BytesIO(contents)) as uploaded_image:
            image = uploaded_image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Invalid image file") from error
    if min(image.size) < 2:
        raise HTTPException(400, "Image dimensions must be at least 2 by 2 pixels")

    # 2. Preprocess for Deep Learning Ensembles
    img_cropped, img_array = preprocess_image(image)

    # 3. GATEKEEPER CHECK (Using EfficientNetV2 array)
    gk_array = preprocess_gatekeeper(image)
    gk_raw_output = model_gatekeeper.predict(gk_array, verbose=0)
    
    # Extract probability based on model output shape
    if gk_raw_output.shape[-1] > 1:
        gk_prob = float(gk_raw_output[0][1]) 
    else:
        gk_prob = float(gk_raw_output[0][0])

    print(f"🤖 GATEKEEPER CONFIDENCE: {gk_prob:.4f}")

    # Tunable threshold (Optimized via ROC Curve in Colab)
    GATEKEEPER_THRESHOLD = 0.17 
    if gk_prob < GATEKEEPER_THRESHOLD: 
        raise HTTPException(
            status_code=400, 
            detail=f"Image rejected. Does not appear to be a valid dermoscopic skin lesion. (Confidence: {gk_prob:.2f})"
        )

    # 4. DEEP LEARNING EXTRACTION
    p_dense = model_dense.predict(img_array, verbose=0)
    p_incep = model_incep.predict(img_array, verbose=0) 

    # 5. META-ENSEMBLE FUSION
    X_meta = np.hstack((p_dense, p_incep))
    final_pred_idx = meta_model.predict(X_meta)[0]
    
    # Get highest probability from Meta-Model
    meta_probs = meta_model.predict_proba(X_meta)[0]
    confidence = float(np.max(meta_probs))
    
    # Map to Clinical Data
    diagnosis_name = target_names[final_pred_idx]
    info = clinical_info[final_pred_idx]

    # 6. DUAL GRAD-CAM GENERATION
    heatmap1 = make_gradcam_heatmap(img_array, model_dense, final_pred_idx)
    heatmap2 = make_gradcam_heatmap(img_array, model_incep, final_pred_idx)

    heatmap1 = cv2.resize(heatmap1, (IMG_SIZE, IMG_SIZE))
    heatmap2 = cv2.resize(heatmap2, (IMG_SIZE, IMG_SIZE))

    # Blend Heatmaps (Favor DenseNet slightly)
    combined = 0.6 * heatmap1 + 0.4 * heatmap2
    combined = np.maximum(combined, 0)
    combined /= (np.max(combined) + 1e-8)

    heatmap_uint8 = np.uint8(255 * combined)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)

    # Note: We use img_cropped (the artifact-free version) for the visual output
    original_np = cv2.cvtColor(img_cropped, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_np, 0.65, heatmap_color, 0.55, 0)

    # 7. SAVE IMAGES & SLIDER COMPARISON
    report_id = f"SSAI-{datetime.datetime.now().year}-{uuid.uuid4().hex[:6].upper()}"

    original_path = os.path.join(REPORT_FOLDER, f"{report_id}_original.jpg")
    gradcam_path = os.path.join(REPORT_FOLDER, f"{report_id}_gradcam.jpg")
    comparison_path = os.path.join(REPORT_FOLDER, f"{report_id}_comparison.jpg")

    cv2.imwrite(original_path, original_np)
    cv2.imwrite(gradcam_path, overlay)
    
    # Create Side-by-Side Comparison for the PDF/Slider
    comparison = np.hstack((original_np, overlay))
    cv2.imwrite(comparison_path, comparison)

    # 8. SAVE TO DATABASE 
    report = models.Report(
        report_id=report_id,
        patient_name=patient_name,
        age=age,
        gender=gender,
        doctor_name=doctor_name,
        diagnosis=diagnosis_name,
        cancer_status=info["cancer"],
        probability=round(confidence * 100, 2),
        risk=info["status"],
        original_path=original_path,
        gradcam_path=gradcam_path,
        comparison_path=comparison_path
    )

    db.add(report)
    db.commit()

    return JSONResponse({
        "report_id": report_id,
        "diagnosis": diagnosis_name,
        "cancer_status": info["cancer"],
        "probability": round(confidence * 100, 2),
        "risk": info["status"]
    })

# =========================================================
# PDF GENERATION
# =========================================================

@app.get("/generate-report/{report_id}")
def generate_report(report_id: str, db: Session = Depends(get_db)):
    report = db.query(models.Report).filter(models.Report.report_id == report_id).first()
    if not report:
        raise HTTPException(404, "Report not found")

    file_path = os.path.join(REPORT_FOLDER, f"{report_id}.pdf")
    doc = SimpleDocTemplate(file_path, pagesize=A4)
    styles = getSampleStyleSheet()

    elements = []
    elements.append(Paragraph("<b>SafeSkin AI Medical Report</b>", styles["Title"]))
    elements.append(Spacer(1,20))

    data = [
        ["Report ID", report.report_id],
        ["Patient", report.patient_name],
        ["Age", str(report.age)],
        ["Gender", report.gender],
        ["Doctor", report.doctor_name],
        ["Diagnosis", report.diagnosis],
        ["Risk Level", report.risk],
        ["AI Confidence", f"{report.probability}%"]
    ]

    elements.append(Table(data, colWidths=[150,300]))
    elements.append(Spacer(1,20))

    elements.append(Paragraph("<b>Original Lesion vs AI Activation Map (Grad-CAM)</b>", styles["Heading2"]))
    elements.append(Spacer(1,10))

    elements.append(RLImage(report.comparison_path, width=6*inch, height=3*inch))

    doc.build(elements)

    return FileResponse(file_path, media_type="application/pdf")

# =========================================================
# HISTORY & DELETE
# =========================================================

@app.get("/history")
def get_history(db: Session = Depends(get_db)):
    return db.query(models.Report).all()

@app.delete("/delete-report/{report_id}")
def delete_report(report_id: str, db: Session = Depends(get_db)):
    report = db.query(models.Report).filter(models.Report.report_id == report_id).first()
    if not report:
        raise HTTPException(404, "Report not found")

    for path in [report.original_path, report.gradcam_path, report.comparison_path, os.path.join(REPORT_FOLDER, f"{report_id}.pdf")]:
        if os.path.exists(path):
            os.remove(path)

    db.delete(report)
    db.commit()

    return {"message": "Report deleted successfully"}
