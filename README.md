# GENAI FOR MEDICAL IMAGING, REPORT GENERATION, AND CLINICAL DECISION SUPPORT SYSTEM

**B.Tech Final-Year Capstone Project** — Modular Academic Healthcare AI Prototype

> **MEDICAL SAFETY DISCLAIMER:** This application is strictly an **academic research and educational prototype**, NOT a clinically validated or regulatory-cleared diagnostic device. Predictions must never be treated as confirmed medical diagnoses, and the system never recommends autonomous clinical diagnoses or treatments. Every output requires review by qualified healthcare professionals. Only synthetic demonstration patient identifiers (`SYNTH-DEMO-*`) should be entered in patient metadata fields.

---

## 1. Project Overview

Radiological screening requires pairing visual pattern detection with structured reporting and evidence-grounded clinical literature lookup. This project integrates **three tightly connected modules** into a unified, reproducible Python and Streamlit application:

1. **Medical Image Analysis (`modules/image_preprocessing.py`, `modules/image_analysis.py`, `models/binary_model.py`, `models/model_loader.py`):**
   - Accepts frontal chest X-rays (`PNG`, `JPG`, `JPEG`), validates formats/dimensions/entropy, and normalizes images (`grayscale -> square center crop -> 224x224 INTER_AREA resize -> [-1024, 1024] normalization`).
   - Primary classifier: **Indiana Binary DenseNet-121 (`NORMAL` vs `ABNORMAL` v2)** fine-tuned from the pretrained TorchXRayVision `densenet121-res224-all` backbone on the approved Indiana University / Open-I v2 refined splits.
   - Optional secondary feature: **TorchXRayVision DenseNet-121 (18-class Multi-Label)** preserved separately for exploratory multi-pathology scoring.
   - Generates **Grad-CAM visual saliency maps** on the final DenseNet convolutional feature maps without in-place ReLU mutation issues.
2. **Medical Report Generation (`modules/report_generation.py`, `modules/llm_provider.py`, `modules/pdf_generator.py`):**
   - Synthesizes structured 7-section radiology drafts strictly grounded in actual vision model outputs:
     1. Patient Information *(synthetic demo metadata only)*
     2. Image Information
     3. AI-Generated Findings
     4. Model Confidence
     5. Impression
     6. Relevant Limitations
     7. Suggested Follow-up Discussion Points for Clinician Review
   - Includes a configurable LLM provider interface (`local_demo`, `gemini`, `openai_compatible`, `hf_local`) plus an automated anti-hallucination grounding verifier (`verify_llm_grounding`) and **ReportLab PDF export**.
3. **Clinical Decision Support / RAG Chat (`modules/rag_pipeline.py`, `modules/clinical_support.py`):**
   - Uses **LangChain** recursive text chunking, **SentenceTransformers (`all-MiniLM-L6-v2`)**, and **FAISS (`IndexFlatIP`)** over curated open thoracic radiology reference documents (`data/knowledge_base/*.md`).
   - Enforces a cosine-similarity evidence gate and clinical safety guardrails so insufficient-evidence or autonomous-prescription queries never fabricate citations or treatment instructions.

---

## 2. System Architecture & Data Flow

See detailed Mermaid diagrams in [docs/architecture.md](docs/architecture.md) and [docs/data_flow.md](docs/data_flow.md).

```text
medical-imaging-report-gen/
├── app.py                              # Streamlit entrypoint & navigation sidebar
├── app_config.py                       # Environment-backed configuration
├── config.py                           # Re-exports app_config (avoids xrv sys.path shadowing)
├── requirements.txt                    # Python package dependencies
├── .env.example                        # Safe environment variable template
├── START_PROJECT.bat                   # Windows one-click virtualenv launcher
├── app_pages/                          # 7 Streamlit UI pages
│   ├── dashboard.py                    # Home dashboard & Indiana v2 test metrics
│   ├── image_upload.py                 # Upload, validation & model selection (Binary v2 / 18-class)
│   ├── image_analysis.py               # Prediction confidence, Grad-CAM & score breakdown
│   ├── report_generation.py            # 7-section grounded report & PDF download
│   ├── clinical_support.py             # FAISS RAG chat with source provenance
│   ├── history.py                      # SQLite case browser
│   └── about.py                        # Architecture, stack & documented limitations
├── models/
│   ├── binary_model.py                 # IndianaBinaryDenseNet (2-class head) & artifact saving
│   ├── model_loader.py                 # Separate loaders for Binary v2 and 18-class XRV models
│   └── weights/
│       ├── binary_v2/                  # indiana_densenet121_binary_v2.pt + JSON configs
│       └── *.pt                        # Optional 18-class TorchXRayVision weights
├── modules/                            # Core vision, LLM, RAG, and ReportLab PDF engines
├── training/
│   └── train_binary_classifier.py      # Reproducible Stage 1/2 training + Stage 3 test eval
├── evaluation/
│   ├── prepare_indiana_dataset_v2.py   # Audited Indiana v2 mapping & UID-grouped splits
│   ├── evaluate.py                     # Metrics loaders & system benchmark utilities
│   └── results/                        # metrics_v2.json, confusion_matrix_v2.png, curves, reports
├── database/db.py                      # Parameterized SQLite persistence (analyses, reports, CDS)
├── data/
│   ├── images/images_normalized/       # Unmodified Indiana University CXR PNGs
│   ├── indiana_reports.csv             # Source report annotations (unmodified)
│   ├── indiana_projections.csv         # Source projection metadata (unmodified)
│   ├── processed/                      # Audited v1 and refined v2 label/split audit reports
│   ├── splits/                         # train_v2.csv, val_v2.csv, test_v2.csv (+ preserved v1 splits)
│   └── knowledge_base/                 # Curated Markdown thoracic clinical reference documents
└── tests/                              # Pytest unit, RAG, PDF, model, and Streamlit AppTest suites
```

---

## 3. Indiana University / Open-I v2 Dataset Preparation

- **Dataset:** Indiana University / Open-I Chest X-ray Collection (`Frontal` projections only).
- **Mapping & Split Verification (`data/processed/refined_dataset_summary.json`):**
  - Total supervised frontal images: **2,986** across **2,886** studies (`uid`):
    - `NORMAL` (Class `0`): **1,387** images (**1,343** studies)
    - `ABNORMAL` (Class `1`): **1,599** images (**1,543** studies)
  - Stratified `uid`-grouped splits (reproducible seed `42`):
    - `data/splits/train_v2.csv`: **2,094** images (**2,020** studies; `974` NORMAL / `1,120` ABNORMAL)
    - `data/splits/val_v2.csv`: **447** images (**433** studies; `206` NORMAL / `241` ABNORMAL)
    - `data/splits/test_v2.csv`: **445** images (**433** studies; `207` NORMAL / `238` ABNORMAL) — strictly held out until Stage 3 test evaluation.
  - **Leakage Checks:** `0` study (`uid`) overlap and `0` exact SHA-256 duplicate overlap across all splits.

---

## 4. Binary Model Architecture & Held-Out Test Evaluation (`metrics_v2.json`)

- **Model:** `Indiana Binary DenseNet-121 (NORMAL vs ABNORMAL v2)` (`IndianaBinaryDenseNet`)
- **Architecture:** TorchXRayVision DenseNet-121 backbone (`densenet121-res224-all`) + `Dropout(0.25)` + `Linear(1024, 2)`
- **Checkpoint Path:** `models/weights/binary_v2/indiana_densenet121_binary_v2.pt`
- **Training Regime (`training/train_binary_classifier.py`, seed `42`, CPU):**
  - Stage 1 (Epochs `1–8`): Frozen backbone feature warmup; Stage 2 (Epochs `9–11`): Augmented `denseblock4 + norm5 + classifier` fine-tuning with early stopping (`patience=3`).
  - Best validation checkpoint selected at **Epoch 3 (`stage1_head_warmup`)**: Best validation accuracy = **77.18%**, Validation Macro-F1 = **0.7717**, Validation ROC-AUC = **0.8332**. Final epoch training accuracy = **76.22%**.
- **Single Held-Out Test Evaluation on `data/splits/test_v2.csv` (`445` images):**
  - **Test Accuracy:** **71.91%** (`320 / 445` correct, `125` incorrect)
  - **Macro Precision / Recall / F1:** `0.7277` / `0.7248` / `0.7188`
  - **ABNORMAL Class (Positive):** Precision = `0.7927`, Sensitivity (Recall) = `0.6429`, F1-score = `0.7100` (`support = 238`)
  - **NORMAL Class (Negative):** Precision = `0.6627`, Specificity = `0.8068`, F1-score = `0.7277` (`support = 207`)
  - **ROC-AUC:** `0.7861` | **Mean Inference Time (batch eval):** `80.81 ms/image`
  - **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[167, 40], [85, 153]]`

> **Confidence vs. Accuracy Note:** Individual radiograph softmax scores (shown during image analysis) express per-scan model confidence for `NORMAL` vs `ABNORMAL` and must never be confused with the aggregate `71.91%` held-out test accuracy above.

---

## 5. Documented Dataset & Prototype Limitations (`APPROVED WITH LIMITATIONS`)

1. **Report-Derived Annotations (Not Independent Radiologist Re-Reads):** Training/test labels come from historical `indiana_reports.csv` `Problems`/`MeSH` indexing rather than prospective independent radiologist pixel-level re-grading of all scans.
2. **Chronic / Healed Thoracic Findings Included in `ABNORMAL`:** Chronic/healed thoracic findings (`Calcified Granuloma`, `Calcinosis`, `Cicatrix`, `Atherosclerosis`) remain in `ABNORMAL` (~325 studies without acute pathology), so `ABNORMAL` represents *"any relevant thoracic finding (acute or chronic)"* rather than acute illness alone.
3. **Co-Occurring Musculoskeletal Tags:** Purely musculoskeletal/skeletal studies (`190` images) were excluded in v2, whereas studies combining a skeletal finding with a genuine pulmonary/cardiac abnormality remain `ABNORMAL` due to the thoracic finding.
4. **No Longitudinal Patient Identifier:** Public Indiana CSVs provide encounter-level `uid`s rather than cross-visit patient IDs; separate visits by the same individual cannot be linked.
5. **Frontal Projection & `224x224` Grayscale Input Constraint:** Trained strictly on frontal (`PA`/`AP`) views downsampled to `224x224` 1-channel grayscale in `[-1024, 1024]`, which can obscure subtle nodules or fine pneumothorax lines. This software is not clinically validated.

---

## 6. Installation, Training, Testing & Launch Commands (Windows PowerShell)

### Environment Setup & Dependencies
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

*(Optional)* Edit `.env` to add a `GEMINI_API_KEY` or `OPENAI_API_KEY`; by default `LLM_PROVIDER=local_demo` runs completely offline with zero paid API keys.

### Train & Evaluate Binary v2 Model (Only if Retraining Is Needed)
```powershell
.\venv\Scripts\python.exe -m training.train_binary_classifier --warmup-epochs 8 --finetune-epochs 5 --batch-size 32 --patience 3 --seed 42
```

### Run Automated Test Suite
```powershell
.\venv\Scripts\python.exe -m pytest -v
```

### Launch the Streamlit Application
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```
*(Or double-click `START_PROJECT.bat`.)*
