# SafeSkin AI V2 — Seven-Class Skin Lesion Classification

V2 is a full-stack dermoscopic classification project with an image gatekeeper, a stacked ensemble and report generation. The repository includes the frontend, backend, model files and a technical excerpt from the lab report.

## Verified implementation

- Upload screening checks pixels for uniformity and unstructured noise, then uses the bundled EfficientNetV2-B0 sigmoid and a second linear classifier on its pooled features. The lesion classifier runs after all checks pass. Its input uses an 80% center crop, CLAHE and 0–1 normalization. [Screening](backend/image_gate.py) · [Preprocessing](backend/main.py#L126)
- The bundled DenseNet201 and InceptionV3 classifiers each end in seven softmax outputs. The API concatenates both sets of scores into 14 inputs for the logistic-regression meta-model and maps its predicted index to Actinic Keratosis, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanoma, Nevus or Vascular Lesion. [Class mapping](backend/main.py#L71) · [Meta-ensemble inference](backend/main.py#L260)
- Grad-CAM targets the selected class in each base network. The API blends the two heatmaps and exposes the result through the browser frontend and PDF reporting workflow. [Grad-CAM](backend/main.py#L165) · [Overlay generation](backend/main.py#L276)
- The local V2 snapshot establishes the seven-class implementation. The public backend at the shared upstream repository implements an older binary inference path. [Public backend source](https://github.com/Sushantku1099/safeskin-backend/blob/main/main.py)

## Review findings

- Earlier project copy listed 91.3% accuracy. Table VII of the lab report gives 75.63% accuracy and 74.50% balanced accuracy and identifies ROC-AUC of about 0.93 as a training-phase result. The README and About page now use the figures in Table VII. The report describes a stratified train, validation and test split. The supplied project has no training notebook or split manifest to independently reproduce the results or verify lesion-level separation. [Lab report, technical excerpt](<docs/SafeSkin2.0 Lab Report (technical excerpt).pdf>) · [README](README.md)
- The binary threshold `0.173` belongs to V1. The V2 API selects a class with `meta_model.predict` and uses the maximum class score as its displayed confidence. [V2 inference](backend/main.py#L265)
- The bundled scikit-learn artifact identifies version 1.6.1, and the Keras artifacts identify version 3.13.2. The local setup pins these versions. The API includes unauthenticated report routes and directly serves stored uploads, so the local run instructions bind to loopback. [Requirements](backend/requirements.txt) · [Report routes](backend/main.py#L381)

## Local setup

The V2 frontend uses port `3001`, the API uses port `8001`, and the default database is `backend/safeskin-v2.db`. Set `DATABASE_URL` in the process environment or in `backend/.env.local` to select a different database. The supplied frontend and backend retain their upstream Git history. [Run commands](README.md#local-setup)

## Gatekeeper verification

The original `0.17` EfficientNetV2 cutoff accepted random noise and several non-dermoscopic photos. The updated gate checks image structure first, retains that cutoff, and applies a second linear classifier to L2-normalized, 1,280-element EfficientNetV2 embeddings. It rejects uploads before lesion inference or report creation. The linear screen uses a margin of `-0.10`, selected on the calibration sample.

The local checks accepted all 48 dermoscopic examples and rejected all 100 unsupported examples across the calibration and fresh sets. The fresh set accounted for 12 dermoscopic and 18 unsupported examples. Tests compared image hashes to exclude byte-for-byte duplicates of fitting examples. Unsupported examples included uniform images, generated noise, logos, everyday objects and retinal fundus photos. The fresh and calibration skin images came from the public ISIC Archive. [ISIC Archive](https://www.isic-archive.com/) · [CIFAR-10 examples](https://huggingface.co/datasets/uoft-cs/cifar10) · [scikit-image examples](https://scikit-image.org/docs/stable/api/skimage.data.html) · [Fundus examples](https://github.com/gabyhernandez074-hub/eye_fundus_retinal_detachment)

Local debugger breakpoints confirmed that rejected uploads did not reach the lesion ensemble and left report history empty. Six real ISIC dermoscopic uploads passed both gates, lesion inference, Grad-CAM, PDF generation and report cleanup. These results describe a limited engineering sample. Clinical screening performance requires a representative independent dataset.

Run the regression tests from the repository root after installing the backend requirements:

```sh
python -m unittest discover -s tests
```

[Fit the linear screen](tools/fit_gatekeeper_screen.py) using the bundled checkpoint and a development directory organized into `dermoscopic`, `photo` and `graphics` subdirectories. The [fitting sample manifest](tools/gatekeeper_development_sources.json) lists the sources. Fixture images stay outside the repository.
