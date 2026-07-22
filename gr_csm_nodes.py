"""
gr_csm_nodes.py
-----------------
ComfyUI custom nodes for CSM-1B (Sesame AI Labs) voice cloning with
{emotion} tag support.

Nodes:
  GRCSMLoader          - loads/caches the CSM-1B model + tokenizers
  GRCSMReferenceVoice  - builds a reference Segment from AUDIO + transcript,
                          chainable so you can supply multi-turn / multi-
                          speaker context
  GRCSMGenerateEmotive - the main node: text with inline {tags} -> AUDIO,
                          using the reference voice(s) as conditioning
  GRCSMEmotionTagHelp  - outputs the supported tag list as a STRING, so you
                          don't have to leave ComfyUI to look it up

Read the README in this repo for setup notes (gated HF checkpoints, ffmpeg
requirement, VRAM expectations).
"""

import gc
import os
import subprocess
import tempfile
import uuid
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio

import folder_paths

from .csm_model import Generator, Segment, load_csm_1b
from .text_chunking import split_into_speech_chunks
from .emotion_profiles import (
    build_ffmpeg_filter_chain,
    scale_profile,
    split_text_by_emotion,
    split_text_by_speaker_and_emotion,
    supported_tags_help,
    EMOTION_PROFILES,
)

CATEGORY = "GraftingRayman/CSM"

# Same folder convention as other CSM ComfyUI wrappers: models/sesame for the
# checkpoint, models/sesame_tokenizer for a local Llama-3.2-1B tokenizer. If
# these are empty/absent, GRCSMLoader falls back to downloading from HF.
_SESAME_DIR = os.path.join(folder_paths.models_dir, "sesame")
folder_paths.add_model_folder_path("sesame", _SESAME_DIR)
_SESAME_TOKENIZER_DIR = os.path.join(folder_paths.models_dir, "sesame_tokenizer")
folder_paths.add_model_folder_path("sesame_tokenizer", _SESAME_TOKENIZER_DIR)

_AUTO_DOWNLOAD = "(auto-download from HuggingFace)"


def _local_checkpoint_options() -> List[str]:
    try:
        files = folder_paths.get_filename_list("sesame")
    except Exception:  # noqa: BLE001
        files = []
    # only offer things that look like weight files
    files = [f for f in files if f.lower().endswith((".pt", ".pth", ".safetensors", ".bin"))]
    return [_AUTO_DOWNLOAD] + files


def _local_tokenizer_options() -> List[str]:
    options = [_AUTO_DOWNLOAD]
    if not os.path.isdir(_SESAME_TOKENIZER_DIR):
        return options

    def _looks_like_tokenizer_dir(path: str) -> bool:
        return os.path.isfile(os.path.join(path, "tokenizer_config.json")) or os.path.isfile(
            os.path.join(path, "tokenizer.json")
        )

    # case 1: tokenizer files sit directly in models/sesame_tokenizer/
    if _looks_like_tokenizer_dir(_SESAME_TOKENIZER_DIR):
        options.append(".")  # "." means "the sesame_tokenizer root itself"

    # case 2: tokenizer files are one level down, e.g. models/sesame_tokenizer/Llama-3.2-1B/
    for entry in sorted(os.listdir(_SESAME_TOKENIZER_DIR)):
        full = os.path.join(_SESAME_TOKENIZER_DIR, entry)
        if os.path.isdir(full) and _looks_like_tokenizer_dir(full):
            options.append(entry)

    return options


def _resolve_tokenizer_path(selection: str) -> str:
    if selection == ".":
        return _SESAME_TOKENIZER_DIR
    return os.path.join(_SESAME_TOKENIZER_DIR, selection)


_MODEL_CACHE: Dict[Tuple, Generator] = {}


def _log(msg: str) -> None:
    print(f"[GR-CSM] {msg}")


def _dtype_from_string(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _comfy_audio_to_mono_tensor(audio: dict, target_sr: int) -> torch.Tensor:
    """ComfyUI AUDIO dict {'waveform': (B,C,T) tensor, 'sample_rate': int} -> mono (T,) float tensor at target_sr."""
    waveform: torch.Tensor = audio["waveform"]
    sr: int = audio["sample_rate"]

    if waveform.dim() == 3:
        waveform = waveform[0]  # drop batch -> (C, T)
    if waveform.dim() == 2 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if waveform.dim() == 2:
        waveform = waveform.squeeze(0)

    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=target_sr)

    return waveform.float()


def _mono_tensor_to_comfy_audio(mono: torch.Tensor, sample_rate: int) -> dict:
    if mono.numel() == 0:
        mono = torch.zeros(1)
    waveform = mono.unsqueeze(0).unsqueeze(0)  # (1, 1, T)
    return {"waveform": waveform.cpu(), "sample_rate": sample_rate}


def _run_ffmpeg_filter(mono: torch.Tensor, sample_rate: int, filter_chain: Optional[str]) -> torch.Tensor:
    """Applies an ffmpeg -af filter chain to a mono float tensor via temp wav files. No-op if filter_chain is None."""
    if not filter_chain:
        return mono

    work_dir = tempfile.gettempdir()
    tag = uuid.uuid4().hex[:8]
    in_path = os.path.join(work_dir, f"gr_csm_in_{tag}.wav")
    out_path = os.path.join(work_dir, f"gr_csm_out_{tag}.wav")

    try:
        # soundfile (not torchaudio.save) - newer torchaudio routes save/load
        # through the torchcodec package, which needs its own DLLs matched to
        # an exact ffmpeg build and is a separate, fragile install on Windows.
        # We're already shelling out to ffmpeg directly below, so there's no
        # reason to go through torchcodec at all for this temp-file roundtrip.
        sf.write(in_path, mono.cpu().numpy().astype(np.float32), sample_rate)

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", in_path,
            "-af", filter_chain,
            out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not os.path.exists(out_path):
            _log(f"ffmpeg filter failed ({result.stderr.strip()[:300]}); returning unprocessed audio for this chunk.")
            return mono

        out_data, out_sr = sf.read(out_path, dtype="float32", always_2d=True)
        out_wave = torch.from_numpy(out_data).mean(dim=1)  # (channels, ) -> mono
        if out_sr != sample_rate:
            out_wave = torchaudio.functional.resample(out_wave, orig_freq=out_sr, new_freq=sample_rate)
        return out_wave.float()
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _crossfade_concat(chunks: List[torch.Tensor], sample_rate: int, crossfade_ms: int) -> torch.Tensor:
    if not chunks:
        return torch.zeros(1)
    chunks = [c for c in chunks if c.numel() > 0]
    if not chunks:
        return torch.zeros(1)
    if len(chunks) == 1 or crossfade_ms <= 0:
        return torch.cat(chunks, dim=0)

    fade_len = int(sample_rate * crossfade_ms / 1000)
    result = chunks[0]
    for nxt in chunks[1:]:
        n = min(fade_len, result.numel(), nxt.numel())
        if n <= 0:
            result = torch.cat([result, nxt], dim=0)
            continue
        fade_out = torch.linspace(1.0, 0.0, n)
        fade_in = torch.linspace(0.0, 1.0, n)
        overlap = result[-n:] * fade_out + nxt[:n] * fade_in
        result = torch.cat([result[:-n], overlap, nxt[n:]], dim=0)
    return result


# --------------------------------------------------------------------------
# Node: GRCSMLoader
# --------------------------------------------------------------------------

class GRCSMLoader:
    """Loads and caches CSM-1B. Checks models/sesame and models/sesame_tokenizer for local files first; falls back to downloading from HuggingFace (requires accepted gated licences + huggingface-cli login) if set to auto-download or nothing local is found."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (_local_checkpoint_options(), {"default": _AUTO_DOWNLOAD, "tooltip": "Pick a local file from models/sesame, or auto-download ckpt.pt from HuggingFace."}),
                "tokenizer": (_local_tokenizer_options(), {"default": _AUTO_DOWNLOAD, "tooltip": "Pick a local Llama-3.2-1B tokenizer dir from models/sesame_tokenizer, or auto-download from HuggingFace."}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "watermark": ("BOOLEAN", {"default": False, "tooltip": "Requires silentcipher installed. Off by default."}),
                "unload_others": ("BOOLEAN", {"default": False, "tooltip": "Free previously cached CSM models from VRAM before loading this one."}),
            }
        }

    RETURN_TYPES = ("GR_CSM_MODEL",)
    RETURN_NAMES = ("csm_model",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, checkpoint, tokenizer, device, dtype, watermark, unload_others):
        if device == "cuda" and not torch.cuda.is_available():
            _log("CUDA requested but not available, falling back to CPU.")
            device = "cpu"

        ckpt_path = None if checkpoint == _AUTO_DOWNLOAD else folder_paths.get_full_path("sesame", checkpoint)
        tokenizer_path = None if tokenizer == _AUTO_DOWNLOAD else _resolve_tokenizer_path(tokenizer)

        key = (device, dtype, watermark, ckpt_path, tokenizer_path)

        if unload_others:
            for k in list(_MODEL_CACHE.keys()):
                if k != key:
                    del _MODEL_CACHE[k]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if key not in _MODEL_CACHE:
            _log(
                f"Loading CSM-1B (checkpoint={'local: ' + ckpt_path if ckpt_path else 'HF download'}, "
                f"tokenizer={'local: ' + tokenizer_path if tokenizer_path else 'HF download'}, "
                f"device={device}, dtype={dtype}, watermark={watermark})..."
            )
            _MODEL_CACHE[key] = load_csm_1b(
                device=device,
                dtype=_dtype_from_string(dtype),
                watermark=watermark,
                ckpt_path=ckpt_path,
                tokenizer_path=tokenizer_path,
            )
            _log("CSM-1B loaded.")
        else:
            _log("Using cached CSM-1B instance.")

        return (_MODEL_CACHE[key],)


# --------------------------------------------------------------------------
# Node: GRCSMReferenceVoice
# --------------------------------------------------------------------------

class GRCSMReferenceVoice:
    """
    Builds a reference Segment (voice-to-clone) from an AUDIO input + exact
    transcript of that audio. Chain multiple of these (via the optional
    'context' input) to give CSM several reference turns, or turns from a
    second speaker for multi-speaker dialogue.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "transcription": ("STRING", {"multiline": True, "default": "", "tooltip": "Exact transcript of the reference audio - accuracy here matters a lot for clone quality."}),
                "speaker_id": ("INT", {"default": 0, "min": 0, "max": 9}),
            },
            "optional": {
                "context": ("GR_CSM_CONTEXT",),
            },
        }

    RETURN_TYPES = ("GR_CSM_CONTEXT",)
    RETURN_NAMES = ("context",)
    FUNCTION = "build"
    CATEGORY = CATEGORY

    def build(self, audio, transcription, speaker_id, context=None):
        if not transcription.strip():
            raise ValueError("[GR-CSM] Reference transcription is empty - CSM needs the exact text spoken in the reference audio.")

        mono = _comfy_audio_to_mono_tensor(audio, target_sr=24000)
        seg = Segment(speaker=speaker_id, text=transcription.strip(), audio=mono)

        existing = list(context) if context else []
        existing.append(seg)
        return (existing,)


# --------------------------------------------------------------------------
# Node: GRCSMGenerateEmotive
# --------------------------------------------------------------------------

class GRCSMGenerateEmotive:
    """
    Generates speech from text containing inline {emotion} AND [S#] speaker
    markers, switching both the cloned voice and the delivery per chunk, e.g.:

        [S0]Hey, are you even listening to me? {shouts} I said get out!
        [S1]{whispers}...okay, I'm going.

    Feed reference voices for every speaker you use via chained GR CSM
    Reference Voice nodes into 'context' (one node per speaker_id - that's
    what tells CSM what S0/S1/etc. actually sound like). Any [S#] with no
    matching reference in 'context' will still generate, but with an
    arbitrary, not-cloned voice for that speaker's first line - CSM's voice
    identity comes entirely from reference audio, not from the number itself.

    LONG-FORM GENERATION: CSM-1B's backbone has a hard 2048-token context
    ceiling (context + text + generated audio share it - baked into the
    pretrained checkpoint, not adjustable). So beyond each [S#]/{emotion}
    split, text is further auto-chunked at sentence boundaries
    (max_chars_per_segment) and generated as a sequence, carrying only the
    most recent `context_window` generated segments forward (plus your
    reference voices, which are always kept) rather than the full unbounded
    history - this is what lets total output run well past what any single
    generate() call could hold, at the cost of one CSM call per chunk.

    Each resulting chunk is generated by CSM separately then run through
    emotion-specific audio post-processing before being cross-faded back
    together. See GRCSMEmotionTagHelp for the full emotion tag list.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "csm_model": ("GR_CSM_MODEL",),
                "text": ("STRING", {"multiline": True, "default": "[S0]Hello, {shouts} watch out! [S1]{whispers}...sorry, false alarm."}),
                "default_speaker_id": ("INT", {"default": 0, "min": 0, "max": 9, "tooltip": "Used for any text before the first [S#] tag, or for the whole line if you don't use [S#] tags at all."}),
                "temperature": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 2.0, "step": 0.05}),
                "topk": ("INT", {"default": 50, "min": 1, "max": 200}),
                "emotion_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "0 = ignore tags (neutral throughout), 1 = as-authored, 2 = exaggerated."}),
                "max_chunk_length_ms": ("INT", {"default": 15000, "min": 1000, "max": 90000, "step": 500}),
                "max_chars_per_segment": ("INT", {"default": 200, "min": 40, "max": 800, "step": 20, "tooltip": "Long text is auto-split at sentence boundaries into pieces no longer than this, so long-form generations stay within CSM's context ceiling and its per-segment quality (which is best at conversational-turn length, not paragraph length). Lower = more, shorter, safer segments."}),
                "context_window": ("INT", {"default": 4, "min": 0, "max": 20, "tooltip": "How many of the most recently generated segments to keep as rolling context (in addition to your reference voices), to keep voices consistent without the context growing forever and eventually exceeding CSM's 2048-token ceiling on long generations. 0 = only ever use your reference voices as context (fastest, least consistent over many segments)."}),
                "crossfade_ms": ("INT", {"default": 40, "min": 0, "max": 500}),
                "carry_voice_context": ("BOOLEAN", {"default": True, "tooltip": "Feed generated segments back in as rolling context (see context_window) to keep every speaker's voice consistent. Turn off for max speed on long generations if some voice drift is acceptable."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "context": ("GR_CSM_CONTEXT",),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        csm_model: Generator,
        text: str,
        default_speaker_id: int,
        temperature: float,
        topk: int,
        emotion_intensity: float,
        max_chunk_length_ms: int,
        max_chars_per_segment: int,
        context_window: int,
        crossfade_ms: int,
        carry_voice_context: bool,
        seed: int,
        context: Optional[List[Segment]] = None,
    ):
        if not text.strip():
            raise ValueError("[GR-CSM] Text is empty.")

        tag_chunks = split_text_by_speaker_and_emotion(text, default_speaker=default_speaker_id)
        if not tag_chunks:
            raise ValueError("[GR-CSM] Nothing to generate after parsing [S#]/{emotion} tags - check your text.")

        # further split any long chunk at sentence boundaries so total output
        # length isn't bounded by a single generate() call's context ceiling
        chunks: List[Tuple[str, str, int]] = []
        for chunk_text, profile_name, chunk_speaker in tag_chunks:
            for piece in split_into_speech_chunks(chunk_text, max_chars_per_segment):
                chunks.append((piece, profile_name, chunk_speaker))

        base_context = list(context) if context else []
        carried_segments: List[Segment] = []
        sample_rate = csm_model.sample_rate

        referenced_speakers = {seg.speaker for seg in base_context}
        used_speakers = {spk for _, _, spk in chunks}
        for spk in sorted(used_speakers - referenced_speakers):
            _log(
                f"WARNING: [S{spk}] is used in the text but no GR CSM Reference Voice with speaker_id={spk} "
                f"was chained into 'context' - that speaker will get an arbitrary, uncloned voice."
            )

        rendered: List[torch.Tensor] = []

        for i, (chunk_text, profile_name, chunk_speaker) in enumerate(chunks):
            profile = EMOTION_PROFILES.get(profile_name, EMOTION_PROFILES["neutral"])
            scaled = scale_profile(profile, emotion_intensity)

            chunk_temp = max(0.1, min(2.0, temperature * scaled.temperature_mult))
            chunk_topk = max(1, min(200, topk + scaled.topk_delta))

            window = carried_segments[-context_window:] if context_window > 0 else []
            gen_context = base_context + window

            _log(
                f"Chunk {i+1}/{len(chunks)} [S{chunk_speaker}][{profile_name}] "
                f"temp={chunk_temp:.2f} topk={chunk_topk} ctx={len(gen_context)}seg: {chunk_text[:60]!r}"
            )

            try:
                raw_audio = csm_model.generate(
                    text=chunk_text,
                    speaker=chunk_speaker,
                    context=gen_context,
                    max_audio_length_ms=max_chunk_length_ms,
                    temperature=chunk_temp,
                    topk=chunk_topk,
                    seed=(seed + i) if seed else None,
                )
            except ValueError as exc:
                # context + text exceeded CSM's 2048-token ceiling despite the
                # sliding window - back off to just the reference voices for
                # this one chunk rather than losing the whole render
                _log(f"Chunk {i+1} context too long even after windowing ({exc}); retrying with reference voices only.")
                raw_audio = csm_model.generate(
                    text=chunk_text,
                    speaker=chunk_speaker,
                    context=base_context,
                    max_audio_length_ms=max_chunk_length_ms,
                    temperature=chunk_temp,
                    topk=chunk_topk,
                    seed=(seed + i) if seed else None,
                )

            if carry_voice_context:
                carried_segments.append(Segment(speaker=chunk_speaker, text=chunk_text, audio=raw_audio))

            filter_chain = build_ffmpeg_filter_chain(scaled, sample_rate)
            processed = _run_ffmpeg_filter(raw_audio, sample_rate, filter_chain)
            rendered.append(processed)

        final_audio = _crossfade_concat(rendered, sample_rate, crossfade_ms)
        return (_mono_tensor_to_comfy_audio(final_audio, sample_rate),)


# --------------------------------------------------------------------------
# Node: GRCSMEmotionTagHelp
# --------------------------------------------------------------------------

class GRCSMEmotionTagHelp:
    """Outputs the supported {tag} list as a STRING - wire to a Show Text node or similar."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("tag_help",)
    FUNCTION = "get_help"
    CATEGORY = CATEGORY

    def get_help(self):
        return (supported_tags_help(),)


NODE_CLASS_MAPPINGS = {
    "GRCSMLoader": GRCSMLoader,
    "GRCSMReferenceVoice": GRCSMReferenceVoice,
    "GRCSMGenerateEmotive": GRCSMGenerateEmotive,
    "GRCSMEmotionTagHelp": GRCSMEmotionTagHelp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GRCSMLoader": "GR CSM Loader",
    "GRCSMReferenceVoice": "GR CSM Reference Voice",
    "GRCSMGenerateEmotive": "GR CSM Generate (Emotive)",
    "GRCSMEmotionTagHelp": "GR CSM Emotion Tag Help",
}
