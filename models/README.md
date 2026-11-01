# Open Model Weights

This directory stores local open-source model weights for offline inference:

1. **`indic-transcribe-core/`**: ASR model weights for `bodhan-ai/indic-transcribe-core` (Hindi).
2. **`vakyansh-wav2vec2-hindi-him-4200/`**: CTC forced aligner model weights for `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200`.

### Setup
To populate or refresh model weights locally, run:
```bash
uv run python scripts/download_models.py
```
*(Note: Binary weights `*.safetensors` and `*.bin` are excluded from Git version control due to GitHub repository file size limits).*
