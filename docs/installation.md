# Installation (`docs/installation.md`)

## Verified Environment
* **OS:** Windows (`Build 26300`)
* **GPU:** NVIDIA GeForce RTX 5090 (32 GB VRAM, compute capability `12.0`)
* **Python:** `3.11.6` in `F:\AI\Projects\Srujan\kannadavoice\.venv`
* **PyTorch:** `2.11.0+cu128`

## Setup Steps (Reproducible)
```powershell
C:\Users\msaiadmin\AppData\Local\Programs\Python\Python311\python.exe -m venv F:\AI\Projects\Srujan\kannadavoice\.venv
F:\AI\Projects\Srujan\kannadavoice\.venv\Scripts\python.exe -m pip install --upgrade pip
F:\AI\Projects\Srujan\kannadavoice\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
F:\AI\Projects\Srujan\kannadavoice\.venv\Scripts\python.exe -m pip install -r F:\AI\Projects\Srujan\kannadavoice\requirements\svara_windows.txt
F:\AI\Projects\Srujan\kannadavoice\.venv\Scripts\python.exe -m pip install -r F:\AI\Projects\Srujan\kannadavoice\ComfyUI\requirements.txt
```

## Model Storage
* `models/svara/` — `kenpath/svara-tts-v1`
* `models/snac/` — `hubertsiuzdak/snac_24khz`
* `HF_HOME` is set inside `scripts/svara_core.py` to `models/hf_cache/` so global `C:\` caches are not used.
