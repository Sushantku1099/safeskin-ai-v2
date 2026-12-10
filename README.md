# SafeSkin AI V2

**A full-stack research prototype for dermoscopic image screening and seven-class lesion classification.** SafeSkin checks uploads before running a stacked CNN ensemble, then produces a class prediction, an interactive Grad-CAM overlay, and a downloadable PDF report.

**Stack** · Python 3.12 · FastAPI · TensorFlow / Keras · OpenCV · scikit-learn · SQLAlchemy / SQLite · ReportLab · Bootstrap

## How it works

```mermaid
flowchart TD
    Upload["JPEG or PNG upload"] --> Quality["Image quality checks"]
    Quality -->|Pass| Gate["EfficientNetV2-B0 and linear dermoscopy screen"]
    Quality -->|Reject| Rejected["HTTP 400"]
    Gate -->|Reject| Rejected
    Gate -->|Pass| Prep["Center crop and CLAHE"]
    Prep --> Dense["DenseNet201: 7 class scores"]
    Prep --> Inception["InceptionV3: 7 class scores"]
    Dense --> Meta["Logistic regression: 14 inputs to 7 classes"]
    Inception --> Meta
    Meta --> Result["Class prediction and blended Grad-CAM"]
    Result --> Report["Browser viewer, report history, and PDF"]
```

- **Upload screening.** Pixel checks screen for uniform images and unstructured noise. The gate then evaluates the EfficientNetV2-B0 output and a linear classifier on its pooled features. Rejected uploads return `HTTP 400` before lesion classification or report creation. [Gatekeeper source](backend/image_gate.py)
- **Stacked ensemble.** DenseNet201 and InceptionV3 each produce seven class scores. Logistic regression combines all 14 scores into the final class and model confidence. [Inference source](backend/main.py)
- **Explainability and reporting.** Class-specific Grad-CAM maps from both CNNs are blended for the comparison slider and the ReportLab PDF. SQLAlchemy manages local report history. [Frontend](frontend/index.html) · [Report endpoints](backend/main.py#L327)

The seven classes are actinic keratosis, basal cell carcinoma, benign keratosis, dermatofibroma, melanoma, nevus, and vascular lesion.

## Verification

| Local gatekeeper check | Dermoscopic images accepted | Unsupported images rejected |
| --- | ---: | ---: |
| Calibration set | 36 / 36 | 82 / 82 |
| Separate verification set | 12 / 12 | 18 / 18 |
| **Total** | **48 / 48** | **100 / 100** |

Unsupported examples included generated noise, graphics, everyday photos, and retinal fundus images. Six public ISIC images went through the full local debugger check for inference, Grad-CAM, PDF generation, and report cleanup. These sample results measure upload screening. Clinical performance requires separate validation. [Test method and sources](PROJECT_ANALYSIS.md#gatekeeper-verification)

**Academic ensemble results.** Table VII reports 75.63% accuracy, 74.50% balanced accuracy, and 0.66 macro F1. The report lists a training-phase ROC-AUC of approximately 0.93. Reproducing these figures requires the original training code and split manifest. [Lab report excerpt](<docs/SafeSkin2.0 Lab Report (technical excerpt).pdf>)

## Run locally

Use Python 3.12 and Git LFS. Install Git LFS before cloning to retrieve the three Keras checkpoints.

In one terminal:

```sh
git clone https://github.com/Sushantku1099/safeskin-ai-v2.git
cd safeskin-ai-v2
git lfs pull
cd backend
python3.12 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

From the repository root in a second terminal:

```sh
python3.12 -m http.server 3001 --bind 127.0.0.1 --directory frontend
```

The local frontend runs on port **3001** and the FastAPI docs on port **8001**. The backend creates `backend/safeskin-v2.db` by default. Use de-identified samples and synthetic form details for local testing. [Open the frontend](http://127.0.0.1:3001/) · [Open the API docs](http://127.0.0.1:8001/docs)

Run the gatekeeper regression tests from the repository root:

```sh
./backend/venv/bin/python -m unittest discover -s tests
```

## API

| Endpoint | Result |
| --- | --- |
| `POST /predict` | Screens an upload and returns a class, model confidence, and report ID for accepted images |
| `GET /history` | Lists local reports |
| `GET /generate-report/{report_id}` | Downloads a PDF with the result and Grad-CAM comparison |
| `DELETE /delete-report/{report_id}` | Deletes the report and its generated artifacts |

## Contributors

- **Sushant Sagar** · deep-learning pipeline, API backend, and model tuning
- **Abhishek Choudhary** · UI/UX design, web integration, and testing

[Technical notes and repository map](PROJECT_ANALYSIS.md)
