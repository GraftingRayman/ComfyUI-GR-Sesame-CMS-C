"""
csm_model.py
------------
Core CSM (Conversational Speech Model) architecture and Generator, adapted from
SesameAILabs/csm (generator.py + models.py), for use inside ComfyUI.

Kept intentionally close to the upstream implementation so future upstream
fixes are easy to port. The only behavioural changes vs. upstream:
  - load_csm_1b() accepts an explicit device/dtype and does NOT hard-require CUDA.
  - Watermarking is optional (silentcipher is a heavy extra dependency you may
    not want on a local install) and fails soft if unavailable.
  - Generator.generate() takes pre-tokenized speaker/text/context the same way
    upstream does; GR nodes call it once per emotion-tagged chunk.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
import torchaudio
from huggingface_hub import hf_hub_download
from tokenizers.processors import TemplateProcessing
from transformers import AutoTokenizer

import torch.nn as nn
import torchtune
from torchtune.models import llama3_2
from huggingface_hub import PyTorchModelHubMixin


# --------------------------------------------------------------------------
# Model architecture (verbatim port of SesameAILabs/csm/models.py)
# --------------------------------------------------------------------------

def llama3_2_1B() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=16,
        num_heads=32,
        num_kv_heads=8,
        embed_dim=2048,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )


def llama3_2_100M() -> torchtune.modules.transformer.TransformerDecoder:
    return llama3_2.llama3_2(
        vocab_size=128_256,
        num_layers=4,
        num_heads=8,
        num_kv_heads=2,
        embed_dim=1024,
        max_seq_len=2048,
        intermediate_dim=8192,
        attn_dropout=0.0,
        norm_eps=1e-5,
        rope_base=500_000,
        scale_factor=32,
    )


FLAVORS = {
    "llama-1B": llama3_2_1B,
    "llama-100M": llama3_2_100M,
}


def _prepare_transformer(model):
    embed_dim = model.tok_embeddings.embedding_dim
    model.tok_embeddings = nn.Identity()
    model.output = nn.Identity()
    return model, embed_dim


def _create_causal_mask(seq_len: int, device: torch.device):
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def _index_causal_mask(mask: torch.Tensor, input_pos: torch.Tensor):
    return mask[input_pos, :]


def _multinomial_sample_one_no_sync(probs):
    q = torch.empty_like(probs).exponential_(1)
    return torch.argmax(probs / q, dim=-1, keepdim=True).to(dtype=torch.int)


def sample_topk(logits: torch.Tensor, topk: int, temperature: float):
    logits = logits / max(temperature, 1e-5)
    filter_value = -float("Inf")
    indices_to_remove = logits < torch.topk(logits, topk)[0][..., -1, None]
    scores_processed = logits.masked_fill(indices_to_remove, filter_value)
    scores_processed = torch.nn.functional.log_softmax(scores_processed, dim=-1)
    probs = torch.nn.functional.softmax(scores_processed, dim=-1)
    return _multinomial_sample_one_no_sync(probs)


@dataclass
class ModelArgs:
    backbone_flavor: str
    decoder_flavor: str
    text_vocab_size: int
    audio_vocab_size: int
    audio_num_codebooks: int


class Model(
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://github.com/SesameAILabs/csm",
    pipeline_tag="text-to-speech",
    license="apache-2.0",
):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config

        self.backbone, backbone_dim = _prepare_transformer(FLAVORS[config.backbone_flavor]())
        self.decoder, decoder_dim = _prepare_transformer(FLAVORS[config.decoder_flavor]())

        self.text_embeddings = nn.Embedding(config.text_vocab_size, backbone_dim)
        self.audio_embeddings = nn.Embedding(config.audio_vocab_size * config.audio_num_codebooks, backbone_dim)

        self.projection = nn.Linear(backbone_dim, decoder_dim, bias=False)
        self.codebook0_head = nn.Linear(backbone_dim, config.audio_vocab_size, bias=False)
        self.audio_head = nn.Parameter(
            torch.empty(config.audio_num_codebooks - 1, decoder_dim, config.audio_vocab_size)
        )

    def setup_caches(self, max_batch_size: int) -> None:
        dtype = next(self.parameters()).dtype
        device = next(self.parameters()).device

        with device:
            self.backbone.setup_caches(max_batch_size, dtype)
            self.decoder.setup_caches(max_batch_size, dtype, decoder_max_seq_len=self.config.audio_num_codebooks)

        self.register_buffer("backbone_causal_mask", _create_causal_mask(self.backbone.max_seq_len, device))
        self.register_buffer("decoder_causal_mask", _create_causal_mask(self.config.audio_num_codebooks, device))

    def generate_frame(
        self,
        tokens: torch.Tensor,
        tokens_mask: torch.Tensor,
        input_pos: torch.Tensor,
        temperature: float,
        topk: int,
    ) -> torch.Tensor:
        dtype = next(self.parameters()).dtype
        b, s, _ = tokens.size()

        assert self.backbone.caches_are_enabled(), "backbone caches are not enabled"
        curr_backbone_mask = _index_causal_mask(self.backbone_causal_mask, input_pos)
        embeds = self._embed_tokens(tokens)
        masked_embeds = embeds * tokens_mask.unsqueeze(-1)
        h = masked_embeds.sum(dim=2)
        h = self.backbone(h, input_pos=input_pos, mask=curr_backbone_mask).to(dtype=dtype)

        last_h = h[:, -1, :]
        c0_logits = self.codebook0_head(last_h)
        c0_sample = sample_topk(c0_logits, topk, temperature)
        c0_embed = self._embed_audio(0, c0_sample)

        curr_h = torch.cat([last_h.unsqueeze(1), c0_embed], dim=1)
        curr_sample = c0_sample.clone()
        curr_pos = torch.arange(0, curr_h.size(1), device=curr_h.device).unsqueeze(0).repeat(curr_h.size(0), 1)

        self.decoder.reset_caches()
        for i in range(1, self.config.audio_num_codebooks):
            curr_decoder_mask = _index_causal_mask(self.decoder_causal_mask, curr_pos)
            decoder_h = self.decoder(self.projection(curr_h), input_pos=curr_pos, mask=curr_decoder_mask).to(
                dtype=dtype
            )
            ci_logits = torch.mm(decoder_h[:, -1, :], self.audio_head[i - 1])
            ci_sample = sample_topk(ci_logits, topk, temperature)
            ci_embed = self._embed_audio(i, ci_sample)

            curr_h = ci_embed
            curr_sample = torch.cat([curr_sample, ci_sample], dim=1)
            curr_pos = curr_pos[:, -1:] + 1

        return curr_sample

    def reset_caches(self):
        self.backbone.reset_caches()
        self.decoder.reset_caches()

    def _embed_audio(self, codebook: int, tokens: torch.Tensor) -> torch.Tensor:
        return self.audio_embeddings(tokens + codebook * self.config.audio_vocab_size)

    def _embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        text_embeds = self.text_embeddings(tokens[:, :, -1]).unsqueeze(-2)

        audio_tokens = tokens[:, :, :-1] + (
            self.config.audio_vocab_size * torch.arange(self.config.audio_num_codebooks, device=tokens.device)
        )
        audio_embeds = self.audio_embeddings(audio_tokens.view(-1)).reshape(
            tokens.size(0), tokens.size(1), self.config.audio_num_codebooks, -1
        )

        return torch.cat([audio_embeds, text_embeds], dim=-2)


# --------------------------------------------------------------------------
# Generator (adapted from SesameAILabs/csm/generator.py)
# --------------------------------------------------------------------------

@dataclass
class Segment:
    speaker: int
    text: str
    # (num_samples,), sample_rate = 24_000
    audio: torch.Tensor


def load_llama3_tokenizer(tokenizer_path: Optional[str] = None):
    """
    https://github.com/huggingface/transformers/issues/22794#issuecomment-2092623992

    tokenizer_path: local directory containing the Llama-3.2-1B tokenizer files
    (tokenizer.json, tokenizer_config.json, etc). If None, downloads from the
    HuggingFace hub (meta-llama/Llama-3.2-1B, gated - requires accepted licence).
    """
    tokenizer_source = tokenizer_path or "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    bos = tokenizer.bos_token
    eos = tokenizer.eos_token
    tokenizer._tokenizer.post_processor = TemplateProcessing(
        single=f"{bos}:0 $A:0 {eos}:0",
        pair=f"{bos}:0 $A:0 {eos}:0 {bos}:1 $B:1 {eos}:1",
        special_tokens=[(f"{bos}", tokenizer.bos_token_id), (f"{eos}", tokenizer.eos_token_id)],
    )
    return tokenizer


class Generator:
    def __init__(self, model: Model, watermark: bool = False, tokenizer_path: Optional[str] = None):
        self._model = model
        self._model.setup_caches(1)

        self._text_tokenizer = load_llama3_tokenizer(tokenizer_path)

        device = next(model.parameters()).device
        from transformers import MimiModel, AutoFeatureExtractor

        # Mimi via transformers instead of the `moshi` package - transformers is
        # already a hard requirement for the Llama tokenizer, so this avoids
        # pulling in moshi's own (fairly aggressive) pinned dependency set.
        mimi = MimiModel.from_pretrained("kyutai/mimi").to(device)
        mimi.eval()
        self._audio_tokenizer = mimi
        self._feature_extractor = AutoFeatureExtractor.from_pretrained("kyutai/mimi")

        self._watermarker = None
        if watermark:
            try:
                from watermarking import load_watermarker  # optional, see watermarking.py

                self._watermarker = load_watermarker(device=device)
            except Exception as exc:  # noqa: BLE001
                print(f"[GR-CSM] Watermarking requested but unavailable ({exc}); continuing without it.")

        self.sample_rate = self._feature_extractor.sampling_rate
        self.device = device

    # -- tokenization -----------------------------------------------------

    def _tokenize_text_segment(self, text: str, speaker: int) -> Tuple[torch.Tensor, torch.Tensor]:
        frame_tokens = []
        frame_masks = []

        text_tokens = self._text_tokenizer.encode(f"[{speaker}]{text}")
        text_frame = torch.zeros(len(text_tokens), 33).long()
        text_frame_mask = torch.zeros(len(text_tokens), 33).bool()
        text_frame[:, -1] = torch.tensor(text_tokens)
        text_frame_mask[:, -1] = True

        frame_tokens.append(text_frame.to(self.device))
        frame_masks.append(text_frame_mask.to(self.device))

        return torch.cat(frame_tokens, dim=0), torch.cat(frame_masks, dim=0)

    def _tokenize_audio(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert audio.ndim == 1, "Audio must be single channel"

        frame_tokens = []
        frame_masks = []

        inputs = self._feature_extractor(
            raw_audio=audio.cpu().numpy(),
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            encoder_outputs = self._audio_tokenizer.encode(inputs["input_values"], num_quantizers=32)
        audio_tokens = encoder_outputs.audio_codes.squeeze(0)  # (K, T)
        eos_frame = torch.zeros(audio_tokens.size(0), 1).to(self.device)
        audio_tokens = torch.cat([audio_tokens, eos_frame], dim=1)

        audio_frame = torch.zeros(audio_tokens.size(1), 33).long().to(self.device)
        audio_frame_mask = torch.zeros(audio_tokens.size(1), 33).bool().to(self.device)
        audio_frame[:, :-1] = audio_tokens.transpose(0, 1)
        audio_frame_mask[:, :-1] = True

        frame_tokens.append(audio_frame)
        frame_masks.append(audio_frame_mask)

        return torch.cat(frame_tokens, dim=0), torch.cat(frame_masks, dim=0)

    def _tokenize_segment(self, segment: Segment) -> Tuple[torch.Tensor, torch.Tensor]:
        text_tokens, text_masks = self._tokenize_text_segment(segment.text, segment.speaker)
        audio_tokens, audio_masks = self._tokenize_audio(segment.audio)
        return torch.cat([text_tokens, audio_tokens], dim=0), torch.cat([text_masks, audio_masks], dim=0)

    # -- generation ---------------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        text: str,
        speaker: int,
        context: List[Segment],
        max_audio_length_ms: float = 90_000,
        temperature: float = 0.9,
        topk: int = 50,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        self._model.reset_caches()

        if seed is not None:
            torch.manual_seed(seed)

        max_generation_len = int(max_audio_length_ms / 80)
        tokens, tokens_mask = [], []
        for segment in context:
            segment_tokens, segment_tokens_mask = self._tokenize_segment(segment)
            tokens.append(segment_tokens)
            tokens_mask.append(segment_tokens_mask)

        gen_segment_tokens, gen_segment_tokens_mask = self._tokenize_text_segment(text, speaker)
        tokens.append(gen_segment_tokens)
        tokens_mask.append(gen_segment_tokens_mask)

        prompt_tokens = torch.cat(tokens, dim=0).long().to(self.device)
        prompt_tokens_mask = torch.cat(tokens_mask, dim=0).bool().to(self.device)

        samples = []
        curr_tokens = prompt_tokens.unsqueeze(0)
        curr_tokens_mask = prompt_tokens_mask.unsqueeze(0)
        curr_pos = torch.arange(0, prompt_tokens.size(0)).unsqueeze(0).long().to(self.device)

        max_seq_len = 2048
        max_context_len = max_seq_len - max_generation_len
        if curr_tokens.size(1) >= max_context_len:
            raise ValueError(
                f"[GR-CSM] Context + text too long ({curr_tokens.size(1)} tokens); "
                f"must be below {max_context_len}. Trim reference text/context or reduce chunk length."
            )

        for _ in range(max_generation_len):
            sample = self._model.generate_frame(curr_tokens, curr_tokens_mask, curr_pos, temperature, topk)
            if torch.all(sample == 0):
                break  # eos

            samples.append(sample)

            curr_tokens = torch.cat([sample, torch.zeros(1, 1).long().to(self.device)], dim=1).unsqueeze(1)
            curr_tokens_mask = torch.cat(
                [torch.ones_like(sample).bool(), torch.zeros(1, 1).bool().to(self.device)], dim=1
            ).unsqueeze(1)
            curr_pos = curr_pos[:, -1:] + 1

        if not samples:
            return torch.zeros(1, dtype=torch.float32)

        audio_codes = torch.stack(samples).permute(1, 2, 0)  # (1, K, T)
        with torch.no_grad():
            decoder_outputs = self._audio_tokenizer.decode(audio_codes)
        audio = decoder_outputs.audio_values.squeeze(0).squeeze(0)

        if self._watermarker is not None:
            try:
                from watermarking import CSM_1B_GH_WATERMARK, watermark as apply_watermark

                audio, wm_sample_rate = apply_watermark(
                    self._watermarker, audio, self.sample_rate, CSM_1B_GH_WATERMARK
                )
                audio = torchaudio.functional.resample(audio, orig_freq=wm_sample_rate, new_freq=self.sample_rate)
            except Exception as exc:  # noqa: BLE001
                print(f"[GR-CSM] Watermarking failed at runtime ({exc}); returning unwatermarked audio.")

        return audio.float().cpu()


def load_csm_1b(
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    watermark: bool = False,
    ckpt_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
) -> Generator:
    """
    Loads the sesame/csm-1b checkpoint and wraps it in a Generator.

    ckpt_path: local path to an existing ckpt.pt (or compatible state dict).
        If None, downloads from the HuggingFace hub (gated - requires
        `huggingface-cli login` with an account that accepted the licence).
    tokenizer_path: local directory with the Llama-3.2-1B tokenizer files.
        If None, downloads from the hub (also gated, same requirement).

    Deliberately does NOT use Model.from_pretrained() (the huggingface_hub
    PyTorchModelHubMixin helper) - newer huggingface_hub versions changed how
    it feeds config.json into __init__ and it no longer matches this model's
    signature (TypeError: missing 'config'; see SesameAILabs/csm#83). Instead
    we load a raw state dict directly, which is version-independent.
    """
    model_args = ModelArgs(
        backbone_flavor="llama-1B",
        decoder_flavor="llama-100M",
        text_vocab_size=128_256,
        audio_vocab_size=2051,
        audio_num_codebooks=32,
    )
    model = Model(model_args)

    if ckpt_path is None:
        ckpt_path = hf_hub_download(repo_id="sesame/csm-1b", filename="ckpt.pt")
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    model.to(device=device, dtype=dtype)
    model.eval()
    return Generator(model, watermark=watermark, tokenizer_path=tokenizer_path)
