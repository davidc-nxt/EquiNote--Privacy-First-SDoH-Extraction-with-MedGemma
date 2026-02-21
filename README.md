# 🏥 EquiNote: Privacy-First SDoH Extraction with MedGemma

> **Offline Clinical NLP for Equitable Social Determinants of Health Screening**

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Notebook-blue?logo=kaggle)](https://www.kaggle.com/code/jokerdc/equinote-medgemma-sdoh-extractor)
[![MedGemma](https://img.shields.io/badge/Model-MedGemma_4B-green?logo=google)](https://ai.google.dev/gemma/docs/medgemma)
[![License](https://img.shields.io/badge/License-Apache_2.0-orange)](LICENSE)

## The Problem

Social Determinants of Health (SDoH) drive **80% of health outcomes** (WHO, 2023), yet fewer than **24% of hospitals** systematically screen for them. When clinicians identify social risks in free-text notes, they often go undocumented with proper ICD-10 Z-codes — leading to missed billing, fragmented care, and health equity blind spots.

**Why existing NLP tools fail:** Commercial clinical NLP solutions require sending patient data to cloud APIs. For SDoH data — which includes details about domestic violence, substance abuse, and financial hardship — this creates an **unacceptable privacy risk**.

## The Solution

EquiNote extracts SDoH risk factors from clinical notes, maps them to ICD-10 Z-codes, and runs **entirely offline** — zero patient data ever leaves the hospital network.

```
Clinical Note → Chain-of-Thought Prompt → MedGemma 4B → JSON Parser
    → Evidence Validator (4 checks) → Z-Code Corrector → Structured Output
```

### Key Features

- 🔒 **100% Offline** — True HIPAA compliance by architecture, not policy
- 🧠 **MedGemma-4B** — Google's health AI model as text-only backbone (3.88B params)
- 💡 **Chain-of-Thought Prompting** — Forces the model to quote evidence before generating JSON
- ✅ **4-Layer Validation** — Evidence grounding, word minimum, category matching, deduplication
- 🏷️ **ICD-10 Z-Code Correction** — 15-entry lookup table for accurate billing codes
- 🖥️ **Gradio Web UI** — Interactive demo with 5 sample clinical notes

## Demo Results

| Scenario | Detected | Z-Codes |
|----------|----------|---------|
| Diabetes + job loss + eviction | Financial Hardship | Z59.7 ✓ |
| Elderly + no car + no food | Transportation Barriers + Food Insecurity | Z59.82, Z59.41 ✓ |
| Healthy annual physical | **No SDoH** (zero false alarms) | — ✓ |
| Domestic violence + unsafe housing | Domestic Violence + Absent Family Support | Z63.0, Z63.3 ✓ |
| Veteran + PTSD + alcohol + homeless | Substance Abuse + Social Isolation | Z72.89, Z60.2 ✓ |

## Performance Metrics

| Metric | Result |
|--------|--------|
| Note-level Detection Accuracy | **80%** |
| Domain-level Precision | **40%** |
| Domain-level Recall | **33%** |
| Domain-level F1 | **36%** |
| False alarm rate (healthy patients) | **0%** |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    EquiNote Pipeline                      │
├─────────────────────────────────────────────────────────┤
│  1. Chain-of-Thought Prompt                              │
│     Pre-fill: Analyzing: "                               │
│     → Forces model to quote evidence first               │
│                                                          │
│  2. MedGemma 4B (text-only, no vision tower)            │
│     → 3.88B params, runs on single P100 GPU             │
│                                                          │
│  3. JSON Parser + CoT Fallback                          │
│     → Regex extraction when JSON fails                   │
│                                                          │
│  4. Evidence Validator (4 checks)                        │
│     → Verbatim match, word min, category match, dedup    │
│                                                          │
│  5. Z-Code Corrector                                     │
│     → 15-entry ICD-10 lookup table                       │
└─────────────────────────────────────────────────────────┘
```

## Quick Start

### Run on Kaggle (Recommended)
1. Visit the [Kaggle Notebook](https://www.kaggle.com/code/jokerdc/equinote-medgemma-sdoh-extractor)
2. Click **"Copy & Edit"**
3. Ensure **GPU P100** accelerator is selected
4. Click **"Run All"**
5. Access the Gradio UI via the public link in the output

### Hardware Requirements
- **GPU:** NVIDIA P100 (16GB VRAM) or better
- **Storage:** ~10GB for model weights
- **Inference:** 5-15 seconds per note

## Project Structure

```
├── equinote_notebook.py    # Main notebook (all-in-one pipeline)
├── sdoh_dataset.jsonl      # Evaluation dataset (10 notes)
├── kernel-metadata.json    # Kaggle kernel configuration
├── WRITEUP.md              # Competition write-up
└── README.md               # This file
```

## Competition

This project was built for the [MedGemma Impact Challenge](https://www.kaggle.com/competitions/med-gemma-impact-challenge) on Kaggle.

## License

Apache 2.0
