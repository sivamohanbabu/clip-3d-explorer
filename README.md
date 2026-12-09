# CLIP 3D Architecture Explorer — arXiv:2103.00020

An interactive 3D web application explaining **"Learning Transferable Visual Models From Natural Language Supervision"** ([arXiv:2103.00020](https://arxiv.org/pdf/2103.00020)) by Alec Radford et al. (OpenAI, ICML 2021).

## Features
- **Interactive 3D CLIP Dual-Encoder Pipeline (`engine3d.js`)**:
  - 360° orbit camera, scroll zoom, camera presets (*Isometric*, *Vision Tower*, *Text Tower*, *N×N Matrix*, *Top-Down*), and auto-orbit.
  - Step-by-step animated walkthrough across all 6 stages: WIT Batch Input, Dual Encoders (`ResNet-50`, `ViT-B/32`, `ViT-B/16`, `ViT-L/14@336px`), Multimodal L2 Projection, $N \times N$ Cosine Similarity Matrix, Symmetric Cross-Entropy Softmax Loss, and Zero-Shot Prompt Ensembling.
- **Customizable Text Input & Pair Generator (`dataset.js`, `app.js`)**:
  - Generate new `(Image, Text)` pairs from any custom text, update an active Text Tower caption $T_j$ to observe mismatch penalties, add custom zero-shot prompts, or upload custom images.
  - Inspect tokenized `[SOS] ... [EOS]` sequences and side-by-side Pair A vs. Pair B zero-shot predictions.
- **Paper Breakdown, Robustness Benchmarks & Quiz**:
  - WIT-400M training setup, 80-prompt ensembling, Table 1 (ResNet-50 `59.6%` to ViT-L/14@336px `76.2%`), Table 2 (ImageNet-R `88.9%`, ImageNet-Sketch `60.2%`, ObjectNet `72.3%`), and a 5-question quiz.

## Run Locally
```bash
cd /home/sivamohanbabu/clip-3d-explorer
python3 -m http.server 8080
```
Open `http://localhost:8080/index.html` in your browser.
