# Kannada Voiceover TTS (`Svara-TTS v1` + ComfyUI)

Local Kannada Text-to-Speech (TTS) pipeline built with **`kenpath/svara-tts-v1`**, **`hubertsiuzdak/snac_24khz`**, and **ComfyUI**, isolated inside `F:\AI\Projects\Srujan\kannadavoice\`.

## Project Layout

```text
kannadavoice/
├── .venv/                         # Dedicated Python 3.11.6 + PyTorch 2.11+cu128 venv
├── ComfyUI/                       # Isolated ComfyUI installation
├── models/
│   ├── svara/                     # kenpath/svara-tts-v1 weights
│   ├── snac/                      # hubertsiuzdak/snac_24khz codec
│   └── hf_cache/                  # Project-local Hugging Face cache
├── custom_nodes/ComfyUI-SvaraTTS/ # Custom ComfyUI nodes (Loader, Generate, Chunker, Export)
├── scripts/
│   ├── svara_core.py              # Shared inference, prompt builder, SNAC decoder, chunker
│   ├── test_svara.py              # Standalone Kannada inference test
│   ├── evaluate_audio.py          # Objective WAV signal quality report
│   ├── test_reliability.py        # Edge-case & reliability test suite
│   └── stop_tts.ps1               # Project-only safe shutdown script
├── workflows/
│   └── kannada_tts_workflow.json  # ComfyUI workflow (Load -> Generate -> Preview/Save)
├── outputs/
│   ├── audio/                     # Generated 24 kHz PCM-16 WAV files
│   └── evaluation/                # Audio metrics & evaluation reports
├── datasets/                      # Reserved for optional custom voice dataset
├── checkpoints/                   # Reserved for optional LoRA adapters
├── logs/
├── requirements/
└── docs/
```

## Quick Start

### 1. Activate Environment
```powershell
cd F:\AI\Projects\Srujan\kannadavoice
.\.venv\Scripts\Activate.ps1
```

### 2. Run Standalone Kannada Inference
```powershell
python scripts\test_svara.py --speaker "Kannada (Female)" --dtype bfloat16
python scripts\evaluate_audio.py
```

### 3. Start ComfyUI & Import Workflow
```powershell
cd F:\AI\Projects\Srujan\kannadavoice\ComfyUI
..\.venv\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188
```
Open `http://127.0.0.1:8188` and drag-and-drop `workflows\kannada_tts_workflow.json`.

### 4. Monitor GPU & Safe Shutdown
Check GPU before running:
```powershell
nvidia-smi
```
Stop **only** this project's processes:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_tts.ps1
```

## Documentation
* [Architecture](docs/architecture.md)
* [Installation](docs/installation.md)
* [Evaluation](docs/evaluation.md)
* [Troubleshooting](docs/troubleshooting.md)
