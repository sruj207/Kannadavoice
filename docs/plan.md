# Kannada TTS in ComfyUI — Implementation Plan (`Svara-TTS v1`)

## 1. Objective

Build a local, natural-sounding **Kannada Text-to-Speech (TTS)** voiceover pipeline in **ComfyUI** using **`kenpath/svara-tts-v1`**, evaluate its out-of-the-box Kannada speech quality (and optional zero-shot cloning), and—if the default voices sound unnatural or don't match your target voice—fine-tune a **LoRA adapter** on your own recorded Kannada voice dataset that plugs directly back into the same ComfyUI workflow.

---

## 2. Feasibility & Link Audit (`Comfy-Org/stable-audio-3`)

* **What `Comfy-Org/stable-audio-3` is:** Repackaged Stability AI **Stable Audio 3** checkpoints (`stable_audio_3_medium`, `stable_audio_3_small_music`, `stable_audio_3_small_sfx`) and text encoders (`t5gemma_b_b_ul2`, optional `qwen3.5_2b_bf16`) for ComfyUI's native audio diffusion pipeline (`CheckpointLoaderSimple` → `EmptyLatentAudio` → `KSampler` → `VAEDecodeAudio` → `SaveAudio`).
* **Why Stable Audio 3 cannot be used directly for Kannada TTS:** Stable Audio 3 is a **music and sound-effects (SFX) latent diffusion model**. It is not a multilingual TTS model and cannot synthesize spoken Kannada from Kannada script.
* **Why you cannot swap TTS weights into Stable Audio 3's sampler nodes:** TTS models (`Svara-TTS`, `IndicF5`, `Indic Parler-TTS`) use completely different architectures and inputs (LLM discrete audio tokens + SNAC codec, flow-matching DiT + Vocos, or Parler-TTS + DAC) rather than `EmptyLatentAudio` / `KSampler` / `VAEDecodeAudio`.
* **How the ComfyUI workflow is achieved:** Install ComfyUI and use a **TTS custom node** (`ComfyUI-SvaraTTS`) that outputs a standard ComfyUI `AUDIO` tensor directly into ComfyUI's native `PreviewAudio` and `SaveAudio` nodes (matching the output stage of the Stable Audio 3 workflow).

---

## 3. Model Audit Summary (Why `Svara-TTS v1` Was Selected)

| Model | License | Architecture & Size | Kannada Control & Naturalness | Fine-Tuning Path |
| :--- | :--- | :--- | :--- | :--- |
| **`kenpath/svara-tts-v1`** *(Primary)* | Apache 2.0 | ~3.3B LLaMA-based + 24 kHz SNAC codec | Native Kannada (`Kannada (Male)` / `Kannada (Female)`), strong conversational cadence, inline emotion tags (`<happy>`, `<sad>`, `<anger>`, `<fear>`, `<clear>`). Also has `kenpath/svara-tts-voiceclone-beta`. | **LoRA / QLoRA** via `Unsloth` + `TRL` + `peft` (~7.2–11 GB VRAM). |
| **`ai4bharat/IndicF5`** *(Backup / Zero-Shot)* | MIT | ~0.3–0.4B F5-TTS DiT + 24 kHz Vocos | Zero-shot voice cloning from a 3–10s reference `.wav` + Kannada transcript; strong *ottakshara* and retroflex handling. | Adapter/LoRA (~12–16 GB VRAM); full CFM training needs 40–80 GB VRAM. |
| **`ai4bharat/indic-parler-tts`** *(Backup / Prompted)* | Apache 2.0 | ~0.9–1B Parler-TTS Mini + 44.1 kHz DAC | Text-description speaker/style prompts; clean 44.1 kHz output. | Hugging Face `parler-tts` training script (~12–16 GB frozen text encoder, >24 GB full). |

---

## 4. Device Hardware & Environment Audit

Observed specs on this Windows workstation:

* **GPU:** `NVIDIA GeForce RTX 5090` — **32,607 MiB (~32 GB) VRAM** (Driver `621.14`, `nvcc` CUDA `12.9`, CUDA UMD `13.5`)
  * **Important live constraint:** At audit time, **25,241 MiB** of VRAM was already occupied by an active host workload (~7.3 GB free). Closing/pausing that workload restores full ~32 GB capacity.
* **CPU & System RAM:** 24 logical processors (`Intel64 Family 6 Model 198 Stepping 2`), **63.38 GB** total RAM (**39.92 GB** available).
* **Disk Storage:** `F:\` has **616.63 GB free** (931.51 GB total); `C:\` has **169.51 GB free** (930.52 GB total).
* **Installed Tooling:** `git`, `conda`, `uv`, `ffmpeg`, Python `3.10`, `3.11`, `3.13`, `3.14` (default `python` on PATH is `3.14.0`). Existing PyTorch directories detected under `F:\AI\Softwares\Pytorch_12.8` and `F:\AI\Softwares\Pytorch_3.11`. No existing ComfyUI installation was found on `C:\` or `F:\`.

### Capacity Verdict for `Svara-TTS v1`

* **FP16 Inference (~7.2 GB VRAM):** Fits easily on RTX 5090 (free existing VRAM first for comfortable headroom).
* **FP8 / INT4 Inference (~1.8–6 GB VRAM):** Fits even alongside existing GPU workloads (`srikantp/svara-tts-v1-fp8` or quantized GGUF).
* **LoRA / QLoRA Fine-Tuning (~7.2–11 GB VRAM):** Fits comfortably within 32 GB VRAM once the active GPU workload is freed.

---

## 5. Step-by-Step Implementation Plan

### Phase 1 — Environment & VRAM Preparation

1. **Free GPU VRAM (User Check):**
   * Verify what is occupying ~25.2 GB VRAM on the RTX 5090 (`nvidia-smi` / Task Manager) and close/pause it before running FP16 inference or LoRA training, or confirm if we should start with FP8/4-bit quantized inference.
2. **Inspect / Provision Python 3.11 + CUDA 12.8+ Environment:**
   * Do **not** use the default Python `3.14.0` (many speech, `snac`, and ComfyUI dependencies lack Python 3.14 wheels).
   * Check `F:\AI\Softwares\Pytorch_12.8` and `Pytorch_3.11` for reusable CUDA 12.8+ (`sm_120` Blackwell-compatible) PyTorch builds, or create a clean isolated environment under `f:\AI\Projects\Srujan\kannadavoice\.venv` (via `uv` with Python 3.11) installing PyTorch `cu128`+.
3. **Configure Model Cache on `F:\`:**
   * Set `HF_HOME` (e.g., `F:\AI\hf_cache` or `f:\AI\Projects\Srujan\kannadavoice\models`) so multi-gigabyte model downloads stay on `F:\` (616 GB free) instead of `C:\`.

---

### Phase 2 — Standalone `Svara-TTS v1` Setup & Kannada Quality Audit

4. **Install Inference Dependencies (Windows-Native):**
   * `Kenpath/svara-tts-inference` uses `vLLM` + Docker for Linux API serving. For Windows local execution and ComfyUI integration, use native PyTorch + Hugging Face `transformers`:
     * `torch` (CUDA 12.8+)
     * `transformers`, `accelerate`, `huggingface_hub`, `safetensors`
     * `snac` (24 kHz SNAC audio codec decoder)
     * `soundfile`, `numpy`, `scipy`
     * Optional: `Kenpath/indic-text-normalization` for expanding Kannada numbers, dates, currency, and abbreviations before synthesis.
5. **Download `kenpath/svara-tts-v1`:**
   * Pull model weights and tokenizer from Hugging Face (`kenpath/svara-tts-v1`), plus the `hubertsiuzdak/snac_24khz` (or Svara-linked SNAC 24 kHz) codec weights.
6. **Run Standalone Kannada Inference Audit Script:**
   * Create a local test script in `f:\AI\Projects\Srujan\kannadavoice\scripts\test_svara_kn.py` that outputs `.wav` files (24 kHz mono) to `f:\AI\Projects\Srujan\kannadavoice\samples\`.
   * Test across a structured Kannada evaluation set:
     * **Voice profiles:** `Kannada (Male)` and `Kannada (Female)`
     * **Emotion / style tags:** default, `<clear>`, `<happy>`, `<sad>`, `<anger>`
     * **Phonetic stress tests:**
       * Short vs. long vowels (ಅ/ಆ, ಇ/ಈ, ಉ/ಊ, ಎ/ಏ, ಒ/ಓ)
       * Retroflex consonants (ಟ, ಠ, ಡ, ಢ, ಣ, ಳ)
       * Complex *ottaksharas* / conjuncts (ಕ್ಷ, ಜ್ಞ, ಸ್ತ್ರ, ಕ್ಮ, ತ್ವ)
       * Conversational narration, pauses/punctuation, and code-mixed Kanglish/numbers.
7. **Quality Gate & Zero-Shot Alternative Check:**
   * Listen to the generated `.wav` outputs.
   * **Branch A (Satisfied with preset voice):** Proceed directly to Phase 3 (ComfyUI workflow).
   * **Branch B (Want your own voice without full training first):** Optionally test `kenpath/svara-tts-voiceclone-beta` or `ai4bharat/IndicF5` with a clean 5–10s recording of your voice.
   * **Branch C (Sounds robotic / unnatural or need exact custom voice consistency):** Proceed to Phase 3 (wire the base pipeline into ComfyUI) and Phase 4 (LoRA fine-tuning on your own voice dataset).

---

### Phase 3 — ComfyUI Setup & Kannada TTS Workflow

8. **Install ComfyUI on `F:\`:**
   * Clone `comfyanonymous/ComfyUI` to `F:\AI\ComfyUI` (recommended so models and outputs stay on `F:\`), linked to the Python 3.11 + CUDA 12.8+ environment, and install `ComfyUI-Manager`.
9. **Create `ComfyUI-SvaraTTS` Custom Node (`F:\AI\ComfyUI\custom_nodes\ComfyUI-SvaraTTS`):**
   * **`SvaraTTSLoader` node:**
     * Inputs: base model path/repo (`kenpath/svara-tts-v1`), precision (`bf16` / `fp16` / `fp8` / `4bit`), optional `lora_path` (for your Phase 4 fine-tuned `.safetensors` adapter), SNAC codec device.
     * Outputs: `SVARA_MODEL` bundle (cached in VRAM across runs).
   * **`SvaraTTSGenerate` node:**
     * Inputs: `svara_model`, `text` (multiline Kannada text), `speaker` (`Kannada (Male)`, `Kannada (Female)`, or custom fine-tuned speaker ID), `emotion_tag` (`none`, `<clear>`, `<happy>`, `<sad>`, `<anger>`, `<fear>`), `normalize_text` (toggle), `temperature`, `top_p`, `repetition_penalty`, `max_new_tokens`, `seed`.
     * Outputs: standard ComfyUI `AUDIO` dictionary (`{"waveform": tensor[1, 1, N], "sample_rate": 24000}`).
   * **Long-form text chunking:** Automatically split long voiceover scripts by sentence/punctuation (`।`, `.`, `?`, `!`, `\n`) and stitch audio chunks cleanly with short crossfades/silence gaps so multi-paragraph Kannada voiceovers don't hit context limits or degrade prosody.
10. **Create & Verify ComfyUI Workflow JSON:**
    * Export `f:\AI\Projects\Srujan\kannadavoice\workflows\svara_kannada_tts_workflow.json` connecting:
      * `SvaraTTSLoader` → `SvaraTTSGenerate` → `PreviewAudio` + `SaveAudio` (writing `.wav` / `.flac` / `.mp3` to `ComfyUI/output/audio/`).
    * Verify end-to-end execution inside ComfyUI UI (`http://127.0.0.1:8188`).

---

### Phase 4 — Custom Voice Fine-Tuning (If Base Voice Is Unsatisfactory)

11. **Record & Prepare Your Kannada Voice Dataset:**
    * **Target duration:** Start with **20–30 minutes** (minimum ~15 min, ideal 45–90 min) of clean single-speaker Kannada speech in a quiet room with consistent mic distance.
    * **Format:** Uncompressed `.wav`, mono, 24 kHz or 44.1 kHz (will be resampled to 24 kHz for SNAC).
    * **Segmentation & Transcription:**
      * Split recordings into **2–15 second** utterance clips (aligned on natural pauses).
      * Pair every clip with an **exact Unicode Kannada transcript** (matching spoken pronunciation, including punctuation for natural pauses).
      * Store under `f:\AI\Projects\Srujan\kannadavoice\dataset\` (`wavs/` + `metadata.csv`).
12. **Tokenize Audio into SNAC Discrete Tokens:**
    * Run a preprocessing script using the 24 kHz SNAC encoder to convert each `.wav` clip into discrete audio token sequences formatted with the speaker tag and Kannada transcript matching Svara-TTS / Orpheus SFT format.
    * Hold out ~5% of clips as a validation split to monitor overfitting.
13. **LoRA / QLoRA Fine-Tuning on RTX 5090:**
    * Install `unsloth`, `trl`, `peft`, `datasets`, `bitsandbytes`.
    * Train LoRA adapters (`r=64`, `lora_alpha=128`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) using `Unsloth` `FastLanguageModel` + `TRL` `SFTTrainer` with `bf16` (or 4-bit QLoRA if VRAM-constrained).
    * Expected VRAM usage: **~7.2–11 GB VRAM** (comfortably within 32 GB RTX 5090).
    * Save LoRA checkpoints under `f:\AI\Projects\Srujan\kannadavoice\checkpoints\svara-kn-lora\`.
14. **Evaluate & Load Into ComfyUI:**
    * Run the Phase 2 Kannada stress-test script with the LoRA adapter attached and compare against the base model.
    * Select the best checkpoint in the `SvaraTTSLoader` node (`lora_path`) inside ComfyUI—no workflow redesign required.

---

## 6. Proposed Directory Layout

```text
F:\AI\
├── ComfyUI\
│   ├── custom_nodes\
│   │   └── ComfyUI-SvaraTTS\        # Custom Loader + Generator + chunking nodes
│   └── output\audio\                # Generated voiceover outputs
└── Projects\Srujan\kannadavoice\
    ├── .venv\                       # Python 3.11 + PyTorch CUDA 12.8+
    ├── docs\
    │   └── plan.md                  # This plan
    ├── scripts\                     # Standalone inference, dataset prep, LoRA training
    ├── samples\                     # Base vs. fine-tuned Kannada .wav audits
    ├── dataset\                     # Custom voice WAV clips + transcripts (Phase 4)
    ├── checkpoints\                 # Trained LoRA adapters (Phase 4)
    └── workflows\                   # Exportable ComfyUI workflow JSONs
```

---

## 7. Pre-Execution Decisions Needed

1. **ComfyUI install path:** Confirm `F:\AI\ComfyUI` (recommended) vs. inside `f:\AI\Projects\Srujan\kannadavoice\ComfyUI`.
2. **Active GPU VRAM (~25.2 GB currently used):** Confirm whether you can free VRAM before Phase 2/4, or if we should configure Phase 2 for `FP8`/4-bit quantized inference first.
3. **Authorization to begin:** Confirm to start **Phases 1–3** (environment setup, `kenpath/svara-tts-v1` download & Kannada `.wav` audit, and ComfyUI integration).
