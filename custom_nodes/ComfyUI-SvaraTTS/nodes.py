"""ComfyUI custom nodes for Svara-TTS v1 Kannada speech synthesis."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import soundfile as sf
import torch

# Ensure scripts/svara_core.py is importable regardless of ComfyUI working directory
PROJECT_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "scripts" / "svara_core.py").exists()),
    Path(__file__).resolve().parent.parent.parent,
)
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from svara_core import (  # noqa: E402
    PROJECT_ROOT as CORE_ROOT,
    SUPPORTED_EMOTIONS,
    SvaraBundle,
    chunk_kannada_text,
    generate_speech,
    load_svara_bundle,
)

logger = logging.getLogger("ComfyUI-SvaraTTS")

_CACHED_BUNDLES: Dict[Tuple[str, str, str, str, str], SvaraBundle] = {}


class SvaraTTSLoader:
    """Load Svara-TTS v1 LLM and SNAC 24 kHz decoder."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "model_path": ("STRING", {"default": str(CORE_ROOT / "models" / "svara")}),
                "snac_path": ("STRING", {"default": str(CORE_ROOT / "models" / "snac")}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "attn_implementation": (["sdpa", "eager"], {"default": "sdpa"}),
            }
        }

    RETURN_TYPES = ("SVARA_MODEL",)
    RETURN_NAMES = ("svara_model",)
    FUNCTION = "load_model"
    CATEGORY = "audio/SvaraTTS"

    def load_model(
        self,
        model_path: str,
        snac_path: str,
        device: str,
        dtype: str,
        attn_implementation: str,
    ) -> Tuple[SvaraBundle]:
        key = (model_path, snac_path, device, dtype, attn_implementation)
        if key not in _CACHED_BUNDLES:
            bundle = load_svara_bundle(
                model_path=model_path.strip() or None,
                snac_path=snac_path.strip() or None,
                device=device,
                dtype_name=dtype,
                attn_implementation=attn_implementation,
            )
            _CACHED_BUNDLES[key] = bundle
        return (_CACHED_BUNDLES[key],)


class SvaraTTSGenerate:
    """Generate Kannada speech audio from text using Svara-TTS v1."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "svara_model": ("SVARA_MODEL",),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "ನಮಸ್ಕಾರ, ನಿಮ್ಮನ್ನು ಭೇಟಿಯಾಗಿದ್ದು ತುಂಬಾ ಸಂತೋಷವಾಗಿದೆ.",
                    },
                ),
                "speaker": (["Kannada (Female)", "Kannada (Male)"], {"default": "Kannada (Female)"}),
                "emotion": (SUPPORTED_EMOTIONS, {"default": "none"}),
                "chunk_chars": ("INT", {"default": 200, "min": 0, "max": 500, "step": 10}),
                "pause_ms": ("INT", {"default": 120, "min": 0, "max": 2000, "step": 20}),
                "temperature": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.5, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 1.0, "step": 0.05}),
                "repetition_penalty": ("FLOAT", {"default": 1.1, "min": 1.0, "max": 2.0, "step": 0.05}),
                "max_new_tokens": ("INT", {"default": 2048, "min": 128, "max": 4096, "step": 64}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/SvaraTTS"

    def generate(
        self,
        svara_model: SvaraBundle,
        text: str,
        speaker: str,
        emotion: str,
        chunk_chars: int,
        pause_ms: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        max_new_tokens: int,
        seed: int,
    ) -> Tuple[Dict[str, Any]]:
        wav, metrics = generate_speech(
            bundle=svara_model,
            text=text,
            speaker=speaker,
            emotion=emotion,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            chunk_chars=chunk_chars,
            pause_ms=pause_ms,
        )
        logger.info("SvaraTTS generated %.2fs audio in %.2fs (RTF=%.2f)", metrics["audio_duration_s"], metrics["generation_time_s"], metrics["rtf"])
        waveform = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        return ({"waveform": waveform, "sample_rate": svara_model.sample_rate},)


class KannadaTextChunker:
    """Preview sentence-aware Kannada text chunking without breaking words."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": ""}),
                "max_chars": ("INT", {"default": 200, "min": 40, "max": 500, "step": 10}),
            }
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("chunks_preview", "chunk_count")
    FUNCTION = "chunk_text"
    CATEGORY = "audio/SvaraTTS"

    def chunk_text(self, text: str, max_chars: int) -> Tuple[str, int]:
        chunks = chunk_kannada_text(text, max_chars=max_chars)
        preview = "\n---\n".join(chunks)
        return (preview, len(chunks))


class SvaraAudioExport:
    """Export ComfyUI AUDIO to a 24 kHz PCM-16 WAV file in outputs/audio/."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "kannada_tts"}),
                "output_dir": ("STRING", {"default": str(CORE_ROOT / "outputs" / "audio")}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("wav_path",)
    FUNCTION = "export_wav"
    OUTPUT_NODE = True
    CATEGORY = "audio/SvaraTTS"

    def export_wav(self, audio: Dict[str, Any], filename_prefix: str, output_dir: str) -> Tuple[str]:
        target_dir = Path(output_dir.strip() or str(CORE_ROOT / "outputs" / "audio"))
        target_dir.mkdir(parents=True, exist_ok=True)

        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        if isinstance(waveform, torch.Tensor):
            arr = waveform.squeeze().detach().float().cpu().numpy()
        else:
            arr = np.asarray(waveform, dtype=np.float32).squeeze()

        existing = list(target_dir.glob(f"{filename_prefix}_*.wav"))
        idx = len(existing) + 1
        out_path = target_dir / f"{filename_prefix}_{idx:04d}.wav"
        sf.write(str(out_path), np.clip(arr, -1.0, 1.0), sample_rate, subtype="PCM_16")
        return (str(out_path),)


NODE_CLASS_MAPPINGS = {
    "SvaraTTSLoader": SvaraTTSLoader,
    "SvaraTTSGenerate": SvaraTTSGenerate,
    "KannadaTextChunker": KannadaTextChunker,
    "SvaraAudioExport": SvaraAudioExport,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SvaraTTSLoader": "Svara TTS Loader",
    "SvaraTTSGenerate": "Svara TTS Generate",
    "KannadaTextChunker": "Kannada Text Chunker",
    "SvaraAudioExport": "Svara Audio Export (WAV)",
}
