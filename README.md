<div align="center">

# 🛡️ SafeSkin AI 2.0
**Next-Generation AI-Powered Skin Cancer Detection System**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&style=for-the-badge)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&style=for-the-badge)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep_Learning-FF6F00?logo=tensorflow&style=for-the-badge)](https://tensorflow.org)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-Frontend-7952B3?logo=bootstrap&style=for-the-badge)](https://getbootstrap.com/)
[![Status](https://img.shields.io/badge/Status-Research_Prototype-blue?style=for-the-badge)](#)

*Deep Learning Meta-Ensemble • Decoupled Grad-CAM • Automated Clinical Reporting*

</div>

---

## 📌 Overview
**SafeSkin AI 2.0** is a full-stack research prototype for classifying dermoscopic images into seven lesion categories.

### ✨ What's New in Version 2.0?
* **Smart Gatekeeper:** Image quality checks and an `EfficientNetV2`-based screen reject unsupported uploads before lesion inference.
* **Meta-Learning Fusion:** A logistic regression meta-model that combines the class scores from `DenseNet201` and `InceptionV3`.
* **Decoupled Grad-CAM:** Generates heatmaps from the two base models for the selected class.
* **Persistent Database:** SQLAlchemy integration for tracking patient history and reports.

---

## 🧠 System Architecture

### 1. The 3-Stage Intelligence Pipeline
1. **Validation Layer (EfficientNetV2):** Scores whether the upload resembles a dermoscopic image.
2. **Feature Extraction (DenseNet201 + InceptionV3):** Extracts deep spatial hierarchies and multi-scale textures simultaneously.
3. **Meta-Fusion (Logistic Regression):** Learns which base model to trust for specific lesion types, calculating the final 7-class prediction.

### 2. Gatekeeper and Class Selection
The upload gate rejects flat images and unstructured pixel noise. It then checks
the bundled EfficientNetV2 score and a linear dermoscopy screen fitted on its
features. The lesion ensemble runs only when all checks pass. The interface
displays the maximum ensemble class score as confidence. See the [gatekeeper
verification notes](PROJECT_ANALYSIS.md#gatekeeper-verification) for the test scope.

---

## 🔥 Explainable AI (Grad-CAM)
SafeSkin AI uses Gradient-weighted Class Activation Mapping to visualize the base models’ class scores.

* **Mathematical Concept:** `αₖ = GlobalAveragePooling(∂y / ∂Aₖ)`
* **Heatmap Generation:** `Heatmap = ReLU(Σ αₖ Aₖ)`
* **Display:** Blends the two heatmaps and overlays them on the processed image.

---

## Academic Evaluation

The [technical excerpt from the lab report](<docs/SafeSkin2.0 Lab Report (technical excerpt).pdf>)
reports these values in Table VII. The supplied project has no training code
or split manifest for independently reproducing them.

| Metric | Reported value |
| :--- | ---: |
| Accuracy | 75.63% |
| Balanced accuracy | 74.50% |
| Macro recall | 75% |
| Macro precision | 61% |
| Macro F1 | 66% |
| Training-phase ROC-AUC | Approximately 0.93 |

---

## 🖥️ Platform Features

### Frontend (Client-Side)
* **Patient Form:** Collects demographic fields and an image upload in the local app.
* **Interactive AI Dashboard:** Displays dynamic confidence progress bars and risk stratification (e.g., *High Monitoring Required*).
* **Slider Comparison:** Interactive UI to smoothly fade between the raw lesion and the thermal Grad-CAM overlay.

### Backend (Server-Side)
* **Automated PDF Reports:** Utilizes `ReportLab` to compile patient data, AI metrics, and visual evidence into a downloadable medical document.
* **History Management:** SQLite tracking to fetch, view, or delete historical patient scans.

---

## Local setup

Install Git LFS before cloning so the three Keras models are downloaded. If the repository is already cloned, run `git lfs pull`.

From this project folder, start the API in one terminal using Python 3.12.

```sh
cd backend
python3.12 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

From this project folder, start the frontend in a second terminal.

```sh
python3.12 -m http.server 3001 --bind 127.0.0.1 --directory frontend
```

Open [the V2 frontend](http://127.0.0.1:3001/). The default database is `backend/safeskin-v2.db`. Set `DATABASE_URL` in the process environment or in `backend/.env.local` to select a different database. See the [project analysis](PROJECT_ANALYSIS.md) for the verified model pipeline and evaluation evidence.

---

## 🚀 API Endpoints

* **`POST /predict`** : Uploads image & patient data, runs 3-stage pipeline, returns JSON diagnostic.
* **`GET /history`** : Retrieves all historical patient reports from the database.
* **`GET /generate-report/{id}`** : Dynamically generates and downloads a clinical PDF.
* **`DELETE /delete-report/{id}`** : Removes a report and its associated image artifacts.

---

## 🧩 Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Backend API** | FastAPI, Python 3.12, Uvicorn |
| **Database** | SQLAlchemy, SQLite |
| **Machine Learning** | TensorFlow 2.17, Keras 3, scikit-learn |
| **Image Processing** | OpenCV (CLAHE), Pillow |
| **Explainability** | Custom Decoupled Grad-CAM |
| **Frontend UI** | HTML5, CSS3, Bootstrap 5, Chart.js, AOS |
| **Document Gen** | ReportLab |

---

## 👨‍💻 Development Team

| Role | Name | Contribution |
| :--- | :--- | :--- |
| 🧠 **AI Architect** | **Sushant Sagar** | Deep Learning Pipeline, API Backend, Model Tuning |
| 💻 **Frontend Lead** | **Abhishek Choudhary** | UI/UX Design, Web Integration, Testing |

---

## 📜 License & Disclaimer

**Academic/Research Use Only:** This project is developed for academic and research purposes. SafeSkin AI is **not** a replacement for professional dermatologists. It is a decision-support system designed to enhance diagnostic confidence. Any real-world medical deployment requires rigorous prospective clinical validation.

<br>

<div align="center">
  <i>Made with ❤️ for Open Source Healthcare Innovation</i><br>
  <b>SafeSkin AI - Empowering Early Detection Through AI 🛡️</b>
</div>