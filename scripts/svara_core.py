"""Shared Svara-TTS v1 inference core for standalone scripts and ComfyUI nodes."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# Project-local paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SVARA_DIR = PROJECT_ROOT / "models" / "svara"
DEFAULT_SNAC_DIR = PROJECT_ROOT / "models" / "snac"
DEFAULT_HF_CACHE = PROJECT_ROOT / "models" / "hf_cache"

# Ensure Hugging Face caches stay inside the project directory
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE))
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "models" / "torch_cache"))

# Official Svara-TTS v1 token constants (from Kenpath/svara-tts-inference)
BOS_TOKEN = 128000
END_OF_TEXT = 128001
END_OF_TURN = 128009
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
END_OF_AI = 128262
PAD_TOKEN = 128263
AUDIO_TOKEN = 156939
AUDIO_TOKENS_START = 128266
AUDIO_VOCAB_SIZE = 4096

KANNADA_SPEAKERS: Dict[str, str] = {
    "kn_female": "Kannada (Female)",
    "kn_male": "Kannada (Male)",
    "Kannada (Female)": "Kannada (Female)",
    "Kannada (Male)": "Kannada (Male)",
}

SUPPORTED_EMOTIONS = ["none", "<clear>", "<happy>", "<sad>", "<anger>", "<fear>"]


@dataclass
class SvaraBundle:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    snac: SNAC
    device: str
    dtype: torch.dtype
    sample_rate: int = 24000
    model_path: str = ""
    snac_path: str = ""
    load_time_s: float = 0.0


def get_gpu_memory_stats(device: str = "cuda") -> Dict[str, float]:
    """Return current and peak PyTorch CUDA memory usage in MiB."""
    if not torch.cuda.is_available() or not device.startswith("cuda"):
        return {"allocated_mib": 0.0, "reserved_mib": 0.0, "max_allocated_mib": 0.0}
    return {
        "allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024 ** 2), 1),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }


def resolve_dtype(dtype_name: str, device: str) -> torch.dtype:
    name = (dtype_name or "bfloat16").lower()
    if device == "cpu":
        return torch.float32
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def load_svara_bundle(
    model_path: Optional[str] = None,
    snac_path: Optional[str] = None,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    attn_implementation: str = "sdpa",
) -> SvaraBundle:
    """Load Svara-TTS v1 LLM, tokenizer, and SNAC 24 kHz decoder."""
    t0 = time.perf_counter()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    resolved_model = model_path or (
        str(DEFAULT_SVARA_DIR) if (DEFAULT_SVARA_DIR / "config.json").exists() else "kenpath/svara-tts-v1"
    )
    resolved_snac = snac_path or (
        str(DEFAULT_SNAC_DIR) if (DEFAULT_SNAC_DIR / "config.json").exists() else "hubertsiuzdak/snac_24khz"
    )
    dtype = resolve_dtype(dtype_name, device)

    logger.info("Loading tokenizer from %s", resolved_model)
    tokenizer = AutoTokenizer.from_pretrained(resolved_model)

    logger.info("Loading Svara-TTS model from %s (%s, %s)", resolved_model, device, dtype)
    model_kwargs = {"torch_dtype": dtype}
    if attn_implementation and attn_implementation != "auto":
        model_kwargs["attn_implementation"] = attn_implementation

    model = AutoModelForCausalLM.from_pretrained(resolved_model, **model_kwargs)
    model = model.to(device).eval()

    logger.info("Loading SNAC 24kHz decoder from %s", resolved_snac)
    snac_model = SNAC.from_pretrained(resolved_snac).eval().to(device)

    elapsed = time.perf_counter() - t0
    return SvaraBundle(
        model=model,
        tokenizer=tokenizer,
        snac=snac_model,
        device=device,
        dtype=dtype,
        sample_rate=24000,
        model_path=resolved_model,
        snac_path=resolved_snac,
        load_time_s=elapsed,
    )


def build_svara_prompt_ids(
    text: str,
    speaker: str,
    tokenizer: AutoTokenizer,
    emotion: str = "none",
) -> List[int]:
    """Build exact Svara-TTS v1 token IDs matching Kenpath/svara-tts-inference."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Input text cannot be empty.")

    speaker_label = KANNADA_SPEAKERS.get(speaker, speaker)
    if emotion and emotion != "none" and not clean_text.endswith(emotion):
        clean_text = f"{clean_text} {emotion}"

    prompt_str = f"{speaker_label}: {clean_text}"
    text_ids = tokenizer(prompt_str, add_special_tokens=False).input_ids

    return (
        [BOS_TOKEN, START_OF_HUMAN, AUDIO_TOKEN]
        + text_ids
        + [END_OF_HUMAN, END_OF_TURN, START_OF_AI, START_OF_SPEECH]
    )


def decode_audio_tokens_to_waveform(
    generated_ids: List[int],
    snac_model: SNAC,
    device: str,
) -> np.ndarray:
    """De-interleave Svara 7-token-per-frame audio tokens and decode via SNAC 24kHz."""
    c0, c1, c2 = [], [], []
    valid_count = 0

    for tok in generated_ids:
        if tok == END_OF_SPEECH or tok == END_OF_AI:
            break
        if tok < AUDIO_TOKENS_START or tok >= AUDIO_TOKEN:
            continue
        band = valid_count % 7
        code = tok - AUDIO_TOKENS_START - (band * AUDIO_VOCAB_SIZE)
        if code < 0 or code >= AUDIO_VOCAB_SIZE:
            continue
        if band == 0:
            c0.append(code)
        elif band in (1, 4):
            c1.append(code)
        else:
            c2.append(code)
        valid_count += 1

    num_frames = min(len(c0), len(c1) // 2, len(c2) // 4)
    if num_frames == 0:
        raise RuntimeError(
            f"No complete SNAC frames decoded (valid audio tokens={valid_count}, generated={len(generated_ids)})."
        )

    t0 = torch.tensor(c0[:num_frames], dtype=torch.int32, device=device).unsqueeze(0)
    t1 = torch.tensor(c1[: num_frames * 2], dtype=torch.int32, device=device).unsqueeze(0)
    t2 = torch.tensor(c2[: num_frames * 4], dtype=torch.int32, device=device).unsqueeze(0)

    with torch.inference_mode():
        audio_hat = snac_model.decode([t0, t1, t2])

    audio = audio_hat.squeeze().detach().float().cpu().numpy()
    return np.clip(audio, -1.0, 1.0)


def chunk_kannada_text(text: str, max_chars: int = 200) -> List[str]:
    """Split Kannada text at sentence/clause boundaries without breaking words."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = re.split(r"(?<=[।.!?])\s+", clean)
    chunks: List[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            # Split long sentence on commas/words without breaking words
            words = sent.split(" ")
            for word in words:
                if not current:
                    current = word
                elif len(current) + 1 + len(word) <= max_chars:
                    current = f"{current} {word}"
                else:
                    chunks.append(current)
                    current = word
            continue

        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent

    if current:
        chunks.append(current)
    return chunks


def generate_speech(
    bundle: SvaraBundle,
    text: str,
    speaker: str = "Kannada (Female)",
    emotion: str = "none",
    max_new_tokens: int = 2048,
    temperature: float = 0.75,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    seed: int = 42,
    chunk_chars: int = 200,
    pause_ms: int = 120,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate 24 kHz float32 audio for Kannada text (with optional chunking)."""
    if seed is not None and seed >= 0:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    chunks = chunk_kannada_text(text, max_chars=chunk_chars) if chunk_chars > 0 else [text.strip()]
    if not chunks:
        raise ValueError("Input text cannot be empty.")

    if torch.cuda.is_available() and bundle.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    audio_segments: List[np.ndarray] = []
    total_tokens = 0
    pause_samples = int(bundle.sample_rate * max(0, pause_ms) / 1000)

    for idx, chunk in enumerate(chunks):
        prompt_ids = build_svara_prompt_ids(chunk, speaker, bundle.tokenizer, emotion=emotion)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=bundle.device)
        attention_mask = torch.ones_like(input_ids)

        with torch.inference_mode():
            output_ids = bundle.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5) if temperature > 0 else 1.0,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                pad_token_id=PAD_TOKEN,
                eos_token_id=[END_OF_SPEECH, END_OF_AI, END_OF_TURN, END_OF_TEXT],
            )

        gen_tokens = output_ids[0][input_ids.shape[1]:].tolist()
        total_tokens += len(gen_tokens)
        wav = decode_audio_tokens_to_waveform(gen_tokens, bundle.snac, bundle.device)
        audio_segments.append(wav)
        if idx < len(chunks) - 1 and pause_samples > 0:
            audio_segments.append(np.zeros(pause_samples, dtype=np.float32))

    full_audio = np.concatenate(audio_segments) if len(audio_segments) > 1 else audio_segments[0]
    gen_time_s = time.perf_counter() - t_start
    duration_s = len(full_audio) / float(bundle.sample_rate)
    mem = get_gpu_memory_stats(bundle.device)

    metrics = {
        "generation_time_s": round(gen_time_s, 3),
        "audio_duration_s": round(duration_s, 3),
        "rtf": round(gen_time_s / duration_s, 3) if duration_s > 0 else 0.0,
        "generated_tokens": total_tokens,
        "chunks": len(chunks),
        **mem,
    }
    return full_audio, metrics
