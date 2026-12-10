# SafeSkin AI V2 — Technical notes

## Inference pipeline

1. The upload gate checks for uniformity and unstructured pixel noise before running EfficientNetV2-B0. It checks the bundled sigmoid output against `0.17`, then applies a linear classifier to the L2-normalized, 1,280-element pooled features. The linear screen uses a margin of `-0.10`, selected on the calibration set. Rejections occur before lesion inference and report creation. [Gatekeeper implementation](backend/image_gate.py) · [API integration](backend/main.py#L209)
2. Accepted images go through an 80% center crop, resizing, CLAHE, and pixel scaling to 0–1. DenseNet201 and InceptionV3 each return seven softmax scores. The API concatenates the two score vectors and passes the 14 values to the logistic-regression meta-model. Its maximum class score is displayed as model confidence. [Preprocessing](backend/main.py#L128) · [Ensemble inference](backend/main.py#L245)
3. Grad-CAM targets the selected class in each base CNN. The API blends the two heatmaps, saves the overlay and a side-by-side comparison for the local viewer and PDF generator. [Grad-CAM](backend/main.py#L160) · [PDF generation](backend/main.py#L327)

## Gatekeeper verification

The previous EfficientNetV2 cutoff accepted random noise and some non-dermoscopic photos. The updated gate accepted 48 dermoscopic examples and rejected 100 unsupported examples across two local sets. The calibration set accounted for 36 dermoscopic and 82 unsupported examples. A separate set used after calibration accounted for 12 dermoscopic and 18 unsupported examples. The evaluation excluded byte-for-byte duplicates of fitting images.

Unsupported inputs included uniform images, generated noise, logos, everyday photos, and retinal fundus images. The dermoscopic photos came from the public ISIC Archive. [ISIC Archive](https://www.isic-archive.com/) · [CIFAR-10 examples](https://huggingface.co/datasets/uoft-cs/cifar10) · [scikit-image examples](https://scikit-image.org/docs/stable/api/skimage.data.html) · [Fundus examples](https://github.com/gabyhernandez074-hub/eye_fundus_retinal_detachment)

Debugger breakpoints confirmed that rejected uploads bypassed the lesion ensemble and left report history empty. Six real ISIC uploads passed the full workflow through lesion inference, Grad-CAM, PDF generation, and report cleanup. The checks cover a limited engineering sample. Clinical performance requires a representative independent dataset.

The regression tests cover uniform inputs, noise, low and nonfinite scores, supplementary rejection, and acceptance by both classifiers. The fitting script expects development images under `dermoscopic/`, `photo/`, and `graphics/`. [Tests](tests/test_image_gate.py) · [Fitting script](tools/fit_gatekeeper_screen.py) · [Development sample manifest](tools/gatekeeper_development_sources.json)

## Academic ensemble evaluation

| Metric | Value reported in Table VII |
| --- | ---: |
| Accuracy | 75.63% |
| Balanced accuracy | 74.50% |
| Macro recall | 75% |
| Macro precision | 61% |
| Macro F1 | 66% |
| Training-phase ROC-AUC | Approximately 0.93 |

The report describes a stratified train, validation, and test split. Independent reproduction and verification of lesion-level separation require the original training notebook and split manifest. [Lab report excerpt](<docs/SafeSkin2.0 Lab Report (technical excerpt).pdf>)

## Runtime and repository map

| Path | Purpose |
| --- | --- |
| [backend/main.py](backend/main.py) | FastAPI routes, ensemble inference, Grad-CAM, and PDFs |
| [backend/image_gate.py](backend/image_gate.py) | Quality checks and screening decisions |
| [backend/gatekeeper_screen.json](backend/gatekeeper_screen.json) | Fitted linear-screen coefficients |
| [backend/requirements.txt](backend/requirements.txt) | Runtime dependencies, including the Keras and scikit-learn versions used by the model artifacts |
| [frontend/](frontend/) | Static upload, results, comparison slider, and history views |
| [tests/](tests/) | Gatekeeper regression tests |
| [tools/](tools/) | Fitting script and source manifest |

The default local database is `backend/safeskin-v2.db`. Set `DATABASE_URL` in the process environment or `backend/.env.local` to use a different database. The API serves shared report history and stored image artifacts. The documented setup binds to loopback for local testing. [Local setup](README.md#run-locally)
