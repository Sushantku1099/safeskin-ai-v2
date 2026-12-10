<h1 align="center">
  <img src="docs/showcase/cover.jpg" alt="SafeSkin AI V2 — Dermoscopic image screening" width="100%">
</h1>

<h3 align="center">From a dermoscopic upload to an explainable prediction and PDF report</h3>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="https://fastapi.tiangolo.com/"><img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&amp;logo=fastapi&amp;logoColor=white"></a>
  <a href="https://www.tensorflow.org/"><img alt="TensorFlow 2.17" src="https://img.shields.io/badge/TensorFlow-2.17-FF6F00?style=flat-square&amp;logo=tensorflow&amp;logoColor=white"></a>
  <a href="https://keras.io/"><img alt="Keras 3" src="https://img.shields.io/badge/Keras-3-D00000?style=flat-square&amp;logo=keras&amp;logoColor=white"></a>
  <a href="https://getbootstrap.com/"><img alt="Bootstrap 5" src="https://img.shields.io/badge/Bootstrap-5-7952B3?style=flat-square&amp;logo=bootstrap&amp;logoColor=white"></a>
  <a href="https://git-lfs.com/"><img alt="Model checkpoints stored with Git LFS" src="https://img.shields.io/badge/Checkpoints-Git%20LFS-2563EB?style=flat-square"></a>
</p>

<p align="center">
  <a href="#app-preview">App preview</a> ·
  <a href="#model-pipeline">Model pipeline</a> ·
  <a href="#verification">Verification</a> ·
  <a href="#run-locally">Quick start</a> ·
  <a href="PROJECT_ANALYSIS.md">Technical notes</a>
</p>

SafeSkin AI V2 is a full-stack research prototype that screens uploads and classifies dermoscopic images into seven lesion categories. The browser pairs each prediction with a Grad-CAM comparison slider and a downloadable report.

## App preview

[![Original SafeSkin AI V2 results screen showing a lesion prediction and interactive Grad-CAM comparison](docs/showcase/workflow.jpg)](docs/showcase/workflow.jpg)

*Original V2 interface running locally with synthetic form details and a public-domain dermoscopic sample. The result shown is the model output for this demonstration.* [ISIC sample record](https://api.isic-archive.com/api/v2/images/ISIC_0000064/)

| Upload a sample | Browse reports and download PDFs |
| :---: | :---: |
| [![Original V2 upload screen](docs/showcase/upload.jpg)](docs/showcase/upload.jpg) | [![Original V2 report history with a PDF download action](docs/showcase/reports.jpg)](docs/showcase/reports.jpg) |

| Upload screening | Seven-class ensemble | Explainable reporting |
| --- | --- | --- |
| Checks for flat images and unstructured noise, then uses an EfficientNetV2-B0 score and a learned linear screen. | DenseNet201 and InceptionV3 produce seven scores each. Logistic regression combines their 14 scores. | Blends two Grad-CAM maps for the comparison slider, local report history, and a ReportLab PDF. |

## Model pipeline

```mermaid
flowchart LR
    A["JPEG / PNG"] --> B["Quality checks"]
    B -->|Pass| C["EfficientNetV2 + linear screen"]
    B -->|Reject| R["HTTP 400"]
    C -->|Reject| R
    C -->|Pass| D["Center crop + CLAHE"]
    D --> E["DenseNet201 + InceptionV3"]
    E --> F["Logistic regression"]
    F --> G["Prediction · Grad-CAM · PDF"]
```

The gatekeeper rejects unsupported inputs before lesion inference or report creation. Accepted inputs map to actinic keratosis, basal cell carcinoma, benign keratosis, dermatofibroma, melanoma, nevus, or vascular lesion. [Gatekeeper source](backend/image_gate.py) · [Inference and report routes](backend/main.py)

## Verification

| Local gatekeeper check | Dermoscopic images accepted | Unsupported images rejected |
| --- | ---: | ---: |
| Calibration set | 36 / 36 | 82 / 82 |
| Separate verification set | 12 / 12 | 18 / 18 |
| **Total** | **48 / 48** | **100 / 100** |

Negative examples included random noise, graphics, everyday photos, and retinal fundus images. Six public ISIC uploads also passed local debugger checks through lesion inference, Grad-CAM, PDF generation, and report cleanup. These figures describe a limited engineering sample. [Method and data sources](PROJECT_ANALYSIS.md#gatekeeper-verification)

**Academic ensemble evaluation.** Table VII reports **75.63% accuracy**, **74.50% balanced accuracy**, and **0.66 macro F1**. It lists approximately **0.93 ROC-AUC** for the training phase. Reproducing those results requires the original training code and split manifest. [Lab report excerpt, Table VII](<docs/SafeSkin2.0 Lab Report (technical excerpt).pdf>) · [Evaluation notes](PROJECT_ANALYSIS.md#academic-ensemble-evaluation)

## Run locally

Use Python 3.12 and Git LFS. Run the API in one terminal:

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

The local API creates `backend/safeskin-v2.db`. Use de-identified sample images and synthetic form details when trying the app. [Open the local frontend](http://127.0.0.1:3001/) · [Open the local FastAPI docs](http://127.0.0.1:8001/docs)

<details>
<summary>API routes and regression tests</summary>

| Endpoint | Result |
| --- | --- |
| `POST /predict` | Screens an upload and returns a prediction, model confidence, and report ID for accepted images |
| `GET /history` | Lists local reports |
| `GET /generate-report/{report_id}` | Downloads a PDF with the result and Grad-CAM comparison |
| `DELETE /delete-report/{report_id}` | Deletes the report and its generated artifacts |

From the repository root:

```sh
./backend/venv/bin/python -m unittest discover -s tests
```

[Gatekeeper tests](tests/test_image_gate.py) · [Model-fitting script](tools/fit_gatekeeper_screen.py)

</details>

## Contributors

- **Sushant Sagar** · deep-learning pipeline, API development, and model tuning. [GitHub](https://github.com/Sushantku1099) · [LinkedIn](https://www.linkedin.com/in/sushant-sagar-723b65338/)
- **Abhishek Choudhary** · UI/UX design, web integration, and testing.
