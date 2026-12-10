# SafeSkin AI V2 — Seven-Class Skin Lesion Classification

V2 is a full-stack dermoscopic classification project with an image gatekeeper, a stacked ensemble and report generation. The supplied snapshot includes its own frontend, backend, model files, lab report and screen recording.

## Verified implementation

- The bundled EfficientNetV2-B0 gatekeeper has one sigmoid output. The API rejects gatekeeper scores below `0.17`. The classification input uses an 80% center crop, local contrast enhancement with CLAHE and 0–1 normalization. [Preprocessing](backend/main.py#L126) · [Gatekeeper](backend/main.py#L240)
- The bundled DenseNet201 and InceptionV3 classifiers each end in seven softmax outputs. The API concatenates both sets of scores into 14 inputs for the logistic-regression meta-model and maps its predicted index to Actinic Keratosis, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanoma, Nevus or Vascular Lesion. [Class mapping](backend/main.py#L71) · [Meta-ensemble inference](backend/main.py#L260)
- Grad-CAM targets the selected class in each base network. The API blends the two heatmaps and exposes the result through the browser frontend and PDF reporting workflow. [Grad-CAM](backend/main.py#L165) · [Overlay generation](backend/main.py#L276)
- The local V2 snapshot establishes the seven-class implementation. The public backend at the shared upstream repository implements an older binary inference path. [Public backend source](https://github.com/Sushantku1099/safeskin-backend/blob/main/main.py)

## Review findings

- Earlier project copy listed 91.3% accuracy. Table VII of the lab report gives 75.63% accuracy and 74.50% balanced accuracy and identifies ROC-AUC of about 0.93 as a training-phase result. The README and About page now use the figures in Table VII. The report describes a stratified train, validation and test split. The supplied project has no training notebook or split manifest to independently reproduce the results or verify lesion-level separation. [Lab report, technical excerpt](<docs/SafeSkin2.0 Lab Report (technical excerpt).pdf>) · [README](README.md)
- The binary threshold `0.173` belongs to V1. The V2 API selects a class with `meta_model.predict` and uses the maximum class score as its displayed confidence. [V2 inference](backend/main.py#L265)
- The saved gatekeeper rejected generated logos, but it accepted other non-dermoscopic inputs, including a noise image. Broader input screening performance requires a labeled evaluation set.
- The bundled scikit-learn artifact identifies version 1.6.1, and the Keras artifacts identify version 3.13.2. The local setup pins these versions. The API includes unauthenticated report routes and directly serves stored uploads, so the local run instructions bind to loopback. [Requirements](backend/requirements.txt) · [Report routes](backend/main.py#L381)

## Local setup

The V2 frontend uses port `3001`, the API uses port `8001`, and the default database is `backend/safeskin-v2.db`. Set `DATABASE_URL` in the process environment or in `backend/.env.local` to select a different database. The supplied frontend and backend retain their upstream Git history. [Run commands](README.md#local-setup)

## Verification

A local Python debugger checked the output shapes of all four model artifacts, the 14-feature input to the meta-model, the seven-class output, Grad-CAM gradients, and report persistence. HTTP and browser checks exercised valid synthetic uploads, a logo rejected by the saved gatekeeper, the comparison slider, history, PDF generation, and deletion. The API now returns a validation error for out-of-range ages, truncated images, and images that are too small for preprocessing. The frontend served on port `3001` and its script targeted the V2 API on `8001`.
