# SPDX-License-Identifier: MIT
"""Autoregressive 80 ms duplex rollout and streaming Mimi 24 kHz WAV decode.

Loads only lora.pt, audio_proj.pt, and heads.pt (no bridge.pt or separate TTS),
steps NativeDuplex row by row with autoregressive 8-codebook depth decoding and
O(1) causal yield state, and optionally decodes the emitted Mimi codes to a
24 kHz mono PCM16 WAV via a local kyutai/mimi checkpoint.
"""

import argparse
from array import array
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
import wave

import torch
import torch.nn.functional as F

from duplex_training import (
    ADAPTER_FILES,
    AUDIO_VOCAB,
    CODEBOOKS,
    ENCODER_DIM,
    FRAME_SAMPLES,
    MIMI_RATE,
    MIMI_SAMPLES,
    ROW_HZ,
    FrozenRowInput,
    FrozenStub,
    LoRADelta,
    NativeDuplex,
    causal_config,
    output_vocab,
    ple_kwargs,
    require_backbone,
    text_logits,
)
from reload_adapters import DEPTH_HEADS, _count_indexed, build_modules, read_adapter_directory


REJECTED_SHARD_TOKENS = ("bridge", "dots", "talker", "qwen3_tts", "fusion")
SUPPORTED_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _resolve_cache_kwarg(fn, preferred="cache", legacy="past_key_values"):
    """Pick the non-deprecated KV-cache kwarg supported by `fn` across transformers 4.x and 5.x."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return legacy
    if preferred in params:
        return preferred
    return legacy


def _extract_cache_attr(output, preferred="cache", legacy="past_key_values"):
    value = getattr(output, preferred, None)
    if value is None and legacy != preferred:
        value = getattr(output, legacy, None)
    return value


def _resolve_hf_dtype(dtype_spec, record=None):
    """Resolve --dtype ('auto', 'float32', 'bfloat16', 'float16', or torch.dtype) to torch.dtype or None."""
    if isinstance(dtype_spec, torch.dtype):
        if dtype_spec not in SUPPORTED_DTYPES.values():
            raise ValueError(f"unsupported dtype {dtype_spec}")
        return dtype_spec
    if dtype_spec is None or dtype_spec == "auto":
        saved = record.get("dtype") if isinstance(record, dict) else None
        if isinstance(saved, str) and saved in SUPPORTED_DTYPES:
            return SUPPORTED_DTYPES[saved]
        return None
    if dtype_spec not in SUPPORTED_DTYPES:
        raise ValueError(f"dtype must be 'auto' or one of {', '.join(SUPPORTED_DTYPES)}")
    return SUPPORTED_DTYPES[dtype_spec]


def _load_hf_backbone(model_dir, device="cpu", dtype=None):
    """Validate config before loading weights, then load a frozen local HF causal LM."""
    from transformers import AutoConfig, AutoModelForCausalLM

    hf_config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    _reject_retired_hf_config(hf_config)
    hf_config = causal_config(hf_config)
    kwargs = {"local_files_only": True, "config": hf_config}
    dtype_key = "dtype" if hasattr(hf_config, "dtype") else "torch_dtype"
    kwargs[dtype_key] = dtype if dtype is not None else "auto"
    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs).to(device).eval()
    hf_model.requires_grad_(False)
    return hf_model


class StubBackboneAdapter:
    """Wrap FrozenStub (+ optional LoRADelta) behind the single-row streaming contract."""

    def __init__(self, stub, lora=None):
        self.stub = stub
        self.lora = lora
        self.dtype = stub.step.weight.dtype
        self.mode = "stub"

    def embed(self, token_ids):
        return self.stub.embed(token_ids)

    def forward_lm(self, hidden):
        return self.stub.forward_lm(hidden)

    def step(self, inputs_embeds, token_ids=None):
        hidden = self.stub(inputs_embeds)
        if self.lora is not None:
            hidden = hidden + self.lora.delta(inputs_embeds)
        return hidden


class CausalHFBackboneAdapter:
    """Wrap a frozen local Hugging Face causal backbone with KV cache + optional LoRADelta."""

    def __init__(self, model, lora=None, *, norm_after_sum=None):
        embed_layer = model.get_input_embeddings()
        lm_head = model.get_output_embeddings()
        if embed_layer is None or lm_head is None:
            raise ValueError("Hugging Face causal backbone must expose input embeddings and an output LM head")
        self.model = model
        self.lora = lora
        self.embed_layer = embed_layer
        self.row_input = FrozenRowInput(model, norm_after_sum)
        self.lm_head = lm_head
        self.vocab = output_vocab(embed_layer, lm_head)
        self.dtype = embed_layer.weight.dtype
        self._cache_kwarg = _resolve_cache_kwarg(model.base_model.forward)
        self.cache = None
        self.mode = "hf_frozen"

    @property
    def past_key_values(self):
        return self.cache

    @past_key_values.setter
    def past_key_values(self, value):
        self.cache = value

    def reset(self):
        self.cache = None

    def embed(self, token_ids):
        return self.row_input.lookup(token_ids)

    def forward_lm(self, hidden):
        return text_logits(self.model, self.lm_head, hidden.to(self.dtype))

    def step(self, inputs_embeds, token_ids=None):
        out = self.model.base_model(
            inputs_embeds=self.row_input.prepare(inputs_embeds),
            **{self._cache_kwarg: self.cache},
            **ple_kwargs(self.model.base_model, token_ids),
            use_cache=True,
            return_dict=True,
        )
        self.cache = _extract_cache_attr(out, self._cache_kwarg)
        hidden = out.last_hidden_state.to(torch.float32)
        if self.lora is not None:
            hidden = hidden + self.lora.delta(inputs_embeds)
        return hidden


def load_caller_frames_with_meta(shard_path, assistant, device="cpu"):
    """Load caller encoder frames [rows, 1024] and shard identity metadata from an EmiliaDuplex shard."""
    if assistant not in (0, 1):
        raise ValueError("assistant channel must be 0 or 1")
    packed = torch.load(shard_path, weights_only=True, map_location="cpu")
    if not isinstance(packed, dict):
        raise ValueError("shard must be a dict")
    for key in packed:
        lowered = str(key).lower().replace("-", "_")
        if any(bad in lowered for bad in REJECTED_SHARD_TOKENS):
            raise ValueError(f"refusing shard field {key}")
    if "frames" not in packed:
        raise ValueError("shard is missing encoder frames")
    frames = packed["frames"]
    if frames.ndim != 3 or frames.shape[1:] != (2, ENCODER_DIM) or not frames.dtype.is_floating_point or not frames.numel():
        raise ValueError(f"frames must be nonempty float [rows, 2, {ENCODER_DIM}]")
    if "samples" in packed and tuple(packed["samples"].shape) != (frames.shape[0], 2, FRAME_SAMPLES):
        raise ValueError("raw audio, when present, must be 1280 samples per row at 16 kHz")
    meta = {
        "conv": str(packed.get("conv", Path(shard_path).stem)),
        "first_frame": int(packed.get("first_frame", 0)),
    }
    return frames[:, 1 - assistant].to(device=device, dtype=torch.float32), meta


def load_caller_frames(shard_path, assistant, device="cpu"):
    """Load caller encoder frames [rows, 1024] from an aligned EmiliaDuplex shard."""
    frames, _ = load_caller_frames_with_meta(shard_path, assistant, device=device)
    return frames


def write_wav_mono(path, samples, rate=MIMI_RATE):
    """Write a 1D float32 [-1, 1] waveform atomically to a 16-bit mono WAV."""
    path = Path(path)
    if samples.ndim != 1 or not samples.numel():
        raise ValueError("samples must be a nonempty 1D tensor")
    if not torch.isfinite(samples).all():
        raise ValueError("waveform contains non-finite samples")
    clipped = samples.detach().cpu().float().clamp(-1.0, 1.0)
    pcm16 = (clipped * 32767.0).round().to(torch.int16).tolist()
    buf = array("h", pcm16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp_path = Path(temp) / "out.wav"
        with wave.open(str(tmp_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(buf.tobytes())
        tmp_path.replace(path)
    return path.stat().st_size


def write_wav_stereo(path, ch0, ch1, rate=MIMI_RATE):
    """Write two aligned 1D float32 [-1, 1] waveforms atomically to a 16-bit stereo WAV (ch0=caller, ch1=assistant)."""
    path = Path(path)
    if ch0.ndim != 1 or ch1.ndim != 1 or not ch0.numel() or ch0.shape != ch1.shape:
        raise ValueError("stereo channels must be nonempty 1D tensors of matching length")
    if not (torch.isfinite(ch0).all() and torch.isfinite(ch1).all()):
        raise ValueError("waveform contains non-finite samples")
    stacked = torch.stack((ch0.detach().cpu().float(), ch1.detach().cpu().float()), dim=-1).clamp(-1.0, 1.0)
    pcm16 = (stacked * 32767.0).round().to(torch.int16).reshape(-1).tolist()
    buf = array("h", pcm16)
    if sys.byteorder == "big":
        buf.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp_path = Path(temp) / "out.wav"
        with wave.open(str(tmp_path), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(buf.tobytes())
        tmp_path.replace(path)
    return path.stat().st_size


def upsample_16k_to_24k_causal(samples_16k):
    """Strictly causal 2:3 upsampling from 16 kHz (1,280/row) to 24 kHz (1,920/row) with zero future-row lookahead."""
    if samples_16k.ndim != 1 or samples_16k.numel() < FRAME_SAMPLES:
        raise ValueError(f"expected at least one 80 ms row ({FRAME_SAMPLES} samples at 16 kHz)")
    rows = samples_16k.numel() // FRAME_SAMPLES
    usable = samples_16k[: rows * FRAME_SAMPLES].float()
    pairs = usable.reshape(-1, 2)
    x0 = pairs[:, 0]
    x1 = pairs[:, 1]
    x_prev = torch.cat((torch.zeros(1, dtype=x0.dtype, device=x0.device), x1[:-1]))
    y0 = (x_prev + 2.0 * x0) / 3.0
    y1 = (2.0 * x0 + x1) / 3.0
    y2 = x1
    return torch.stack((y0, y1, y2), dim=-1).reshape(rows, MIMI_SAMPLES)


def read_wav_caller_24k(path, channel=None, *, caller_side="a"):
    """Read a 16 kHz or 24 kHz mono/stereo PCM16 WAV into causal 80 ms 24 kHz rows [rows, 1920]."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        if width != 2 or rate not in (16000, MIMI_RATE):
            raise ValueError(f"expected 16 kHz or 24 kHz PCM16 WAV (got {rate} Hz, {width * 8}-bit)")
        if channel is None:
            channel = 0 if channels == 1 else "ab".index(caller_side)
        if not 0 <= channel < channels:
            raise ValueError(f"channel {channel} out of range for {channels}-channel WAV")
        nframes = wav.getnframes()
        pcm = array("h")
        pcm.frombytes(wav.readframes(nframes))
    if sys.byteorder == "big":
        pcm.byteswap()
    if len(pcm) != nframes * channels:
        raise ValueError("truncated WAV samples")
    mono = torch.frombuffer(pcm, dtype=torch.int16).reshape(nframes, channels)[:, channel].contiguous().float() / 32768.0
    if rate == 16000:
        return upsample_16k_to_24k_causal(mono), rate
    rows = mono.numel() // MIMI_SAMPLES
    if rows < 1:
        raise ValueError(f"expected at least one 80 ms row ({MIMI_SAMPLES} samples at 24 kHz)")
    return mono[: rows * MIMI_SAMPLES].reshape(rows, MIMI_SAMPLES), rate


def write_real_eval_jsonl(path, conv, side, eot_probs, int_probs, *, first_frame=0, append=False):
    """Write causal per-row predictions compatible with `bun sagas/live-voice/eval/real-eval.ts score`."""
    if side not in ("a", "b"):
        raise ValueError("eval side must be 'a' or 'b'")
    if len(eot_probs) != len(int_probs) or not eot_probs:
        raise ValueError("eot_probs and int_probs must be nonempty and of matching length")
    if first_frame < 0:
        raise ValueError("first_frame must be nonnegative")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if first_frame == 0 and not append:
        payload = json.dumps({
            "conv": conv,
            "side": side,
            "row_ms": 80,
            "eot": [float(v) for v in eot_probs],
            "int": [float(v) for v in int_probs],
        }) + "\n"
    else:
        lines = [
            json.dumps({
                "conv": conv,
                "side": side,
                "row_ms": 80,
                "row": int(first_frame) + idx,
                "eot": float(e),
                "int": float(y),
            })
            for idx, (e, y) in enumerate(zip(eot_probs, int_probs))
        ]
        payload = "\n".join(lines) + "\n"
    if append:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(payload)
    else:
        with TemporaryDirectory(dir=path.parent) as temp:
            tmp = Path(temp) / "eval.jsonl"
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
    return path.stat().st_size


def read_wav_mono(path, expected_rate=MIMI_RATE, channel=0):
    """Read one channel from a PCM16 WAV into a 1D float32 [-1, 1] tensor."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        if width != 2 or rate != expected_rate:
            raise ValueError(f"expected {expected_rate} Hz PCM16 WAV (got {rate} Hz, {width * 8}-bit)")
        if not 0 <= channel < channels:
            raise ValueError(f"channel {channel} out of range for {channels}-channel WAV")
        nframes = wav.getnframes()
        pcm = array("h")
        pcm.frombytes(wav.readframes(nframes))
    if len(pcm) != nframes * channels:
        raise ValueError("truncated WAV samples")
    tensor = torch.frombuffer(pcm, dtype=torch.int16).reshape(nframes, channels)
    return tensor[:, channel].contiguous().float() / 32768.0


def _validate_causal_mimi_config(config):
    if (
        config.sampling_rate != MIMI_RATE
        or config.frame_rate != ROW_HZ
        or config.audio_channels != 1
        or config.codebook_size != AUDIO_VOCAB
        or not config.use_causal_conv
        or config.pad_mode != "constant"
    ):
        raise ValueError("expected a causal mono Mimi checkpoint with 12.5 Hz, 2048-entry codebooks")


class StreamingMimiDecoder:
    """Exact causal 1-row (or k-row) streaming wrapper around Hugging Face MimiModel.decode.

    Maintains decoder_transformer KV cache, left-context caches for every causal MimiConv1d
    in decoder_seanet, and bias-adjusted overlap-add tails for every causal MimiConvTranspose1d
    (upsample and decoder_seanet) so chunked streaming matches continuous causal decode within
    float32 precision without chunk-boundary clicks.
    """

    def __init__(self, model):
        _validate_causal_mimi_config(model.config)
        from transformers.models.mimi.modeling_mimi import (
            MimiConv1d,
            MimiConvTranspose1d,
            MimiResnetBlock,
        )

        self.model = model
        # Transformers 4.57 puts the transformer and upsampler on the parent.
        self.decoder = model.decoder if hasattr(model.decoder, "decoder_transformer") else model
        self.seanet = getattr(self.decoder, "decoder_seanet", model.decoder)
        self._conv1d_cls = MimiConv1d
        self._conv_tr_cls = MimiConvTranspose1d
        self._resnet_cls = MimiResnetBlock
        self._cache_kwarg = _resolve_cache_kwarg(self.decoder.decoder_transformer.forward)
        self.reset()

    def reset(self):
        self.kv_cache = None
        self.conv_caches = {}
        self.tr_tails = {}

    def _run_conv1d(self, mod, x):
        if not mod.causal:
            return mod(x)
        if int(mod.stride.item()) != 1:
            raise ValueError(f"streaming decoder conv1d expects stride 1, got {int(mod.stride.item())}")
        pad = int(mod.padding_total.item())
        key = id(mod)
        if pad > 0:
            prev = self.conv_caches.get(key)
            if prev is None:
                if mod.pad_mode == "constant":
                    prev = torch.zeros(x.shape[0], x.shape[1], pad, device=x.device, dtype=x.dtype)
                elif mod.pad_mode == "replicate":
                    prev = x[..., :1].expand(x.shape[0], x.shape[1], pad).contiguous()
                else:
                    raise ValueError(f"unsupported streaming pad_mode {mod.pad_mode!r}")
            x_padded = torch.cat([prev, x], dim=-1)
            self.conv_caches[key] = x_padded[..., -pad:].detach()
        else:
            x_padded = x
        return mod.conv(x_padded)

    def _run_conv_transpose1d(self, mod, x):
        if not mod.causal or mod.padding_left != 0:
            return mod(x)
        y = mod.conv(x)
        pr = int(mod.padding_right)
        if pr == 0:
            return y
        key = id(mod)
        prev_tail = self.tr_tails.get(key)
        if prev_tail is not None:
            y = y.clone()
            y[..., :pr] = y[..., :pr] + prev_tail
        tail = y[..., -pr:]
        if mod.conv.bias is not None:
            tail = tail - mod.conv.bias.view(1, -1, 1)
        self.tr_tails[key] = tail.detach()
        return y[..., :-pr]

    def _run_resnet(self, mod, x):
        residual = x
        h = x
        for layer in mod.block:
            if isinstance(layer, self._conv1d_cls):
                h = self._run_conv1d(layer, h)
            else:
                h = layer(h)
        if isinstance(mod.shortcut, self._conv1d_cls):
            residual = self._run_conv1d(mod.shortcut, residual)
        else:
            residual = mod.shortcut(residual)
        return residual + h

    @torch.inference_mode()
    def decode_chunk(self, codes_bk_t):
        latents = self.model.quantizer.decode(codes_bk_t)
        h = self._run_conv_transpose1d(self.decoder.upsample, latents) if self.decoder.upsample is not None else latents
        tr_out = self.decoder.decoder_transformer(
            h.transpose(1, 2), **{self._cache_kwarg: self.kv_cache}, use_cache=True, return_dict=True,
        )
        self.kv_cache = _extract_cache_attr(tr_out, self._cache_kwarg)
        h = tr_out.last_hidden_state.transpose(1, 2)
        for layer in self.seanet.layers:
            if isinstance(layer, self._conv1d_cls):
                h = self._run_conv1d(layer, h)
            elif isinstance(layer, self._conv_tr_cls):
                h = self._run_conv_transpose1d(layer, h)
            elif isinstance(layer, self._resnet_cls):
                h = self._run_resnet(layer, h)
            else:
                h = layer(h)
        return h

    @torch.inference_mode()
    def decode_row(self, codes_8):
        if codes_8.ndim != 1 or codes_8.shape[0] != CODEBOOKS:
            raise ValueError("codes_8 must have shape [8]")
        device = next(self.model.parameters()).device
        block = codes_8.to(device=device, dtype=torch.long).view(1, CODEBOOKS, 1)
        audio = self.decode_chunk(block)
        if audio.shape != (1, 1, MIMI_SAMPLES):
            raise ValueError(f"Mimi decode returned unexpected row shape {tuple(audio.shape)}")
        return audio[0, 0].detach().cpu().float()


class StreamingMimiEncoder:
    """Exact causal 1-row (1920 samples @ 24 kHz) streaming Mimi encoder -> 1024-d causal frame."""

    def __init__(self, model, num_quantizers=CODEBOOKS):
        _validate_causal_mimi_config(model.config)
        self.model = model
        self.num_quantizers = num_quantizers
        self.transformer = model.encoder_transformer if hasattr(model.encoder, "_mimiconv1d_layer_names") else None
        self._cache_kwarg = _resolve_cache_kwarg(
            self.transformer.forward if self.transformer is not None else model.encoder.forward
        )
        self.reset()

    def reset(self):
        self.enc_cache = None
        self.pad_cache = None
        self.prev_feat = None

    @torch.inference_mode()
    def encode_row(self, pcm_24k):
        if pcm_24k.ndim != 1 or pcm_24k.shape[0] != MIMI_SAMPLES:
            raise ValueError(f"pcm_24k must be 1D with {MIMI_SAMPLES} samples")
        if not torch.isfinite(pcm_24k).all():
            raise ValueError("input PCM contains non-finite samples")
        device = next(self.model.parameters()).device
        inp = pcm_24k.to(device=device, dtype=torch.float32).view(1, 1, MIMI_SAMPLES)
        if self.transformer is not None:
            # 4.57 exposes the pre-quantization latents only through the individual stages.
            if self.pad_cache is None:
                from transformers.models.mimi.modeling_mimi import MimiConv1dPaddingCache

                encoder = self.model.encoder
                layers = [encoder.get_submodule(name) for name in encoder._mimiconv1d_layer_names]
                layers.append(self.model.downsample)
                self.pad_cache = MimiConv1dPaddingCache(
                    num_layers=len(layers),
                    per_layer_padding=[layer.padding_total for layer in layers],
                    per_layer_padding_mode=[layer.pad_mode for layer in layers],
                    per_layer_in_channels=[layer.in_channels for layer in layers],
                )
            h = self.model.encoder(inp, padding_cache=self.pad_cache)
            enc_out = self.transformer(
                h.transpose(1, 2), **{self._cache_kwarg: self.enc_cache}, use_cache=True, return_dict=True,
            )
            latents = self.model.downsample(enc_out.last_hidden_state.transpose(1, 2), padding_cache=self.pad_cache)
        else:
            enc_out = self.model.encoder(
                inp,
                **{self._cache_kwarg: self.enc_cache},
                padding_cache=self.pad_cache,
                use_streaming=True,
                return_dict=True,
            )
            self.pad_cache = enc_out.padding_cache
            latents = enc_out.latents
        self.enc_cache = _extract_cache_attr(enc_out, self._cache_kwarg)
        feat = latents[0, :, 0].detach().float()
        if feat.shape[0] * 2 != ENCODER_DIM:
            raise ValueError(f"expected 512-d Mimi latent for 1024-d causal frame, got {feat.shape[0]}")
        delta = torch.zeros_like(feat) if self.prev_feat is None else (feat - self.prev_feat)
        self.prev_feat = feat.clone()
        frame = torch.cat([feat, delta], dim=-1).unsqueeze(0)  # [1, 1024]
        return frame


@torch.inference_mode()
def decode_mimi_stream(model, codes, chunk_rows=None):
    """Decode [rows, 8] Mimi codebook IDs causally into [rows * 1920] 24 kHz mono PCM.

    When chunk_rows is None (default), decodes all rolled-out rows in one continuous
    causal pass. When chunk_rows >= 1, streams blocks via StreamingMimiDecoder so every
    causal conv and transposed-conv boundary stays click-free and matches continuous decode.
    """
    if chunk_rows is not None and chunk_rows < 1:
        raise ValueError("chunk_rows must be None or positive")
    if codes.ndim != 2 or codes.shape[1] != CODEBOOKS or codes.dtype != torch.long or not codes.numel():
        raise ValueError("codes must be a nonempty int64 tensor of shape [rows, 8]")
    if int(codes.min()) < 0 or int(codes.max()) >= AUDIO_VOCAB:
        raise ValueError("codec IDs must be in [0, 2048)")
    _validate_causal_mimi_config(model.config)

    rows = codes.shape[0]
    device = next(model.parameters()).device
    codes = codes.to(device)
    if chunk_rows is not None and (
        hasattr(getattr(model, "decoder", None), "decoder_seanet") or hasattr(model, "decoder_transformer")
    ):
        streamer = StreamingMimiDecoder(model)
        chunks = []
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            block = codes[start:stop].T.unsqueeze(0).contiguous()
            audio = streamer.decode_chunk(block)
            expected = (stop - start) * MIMI_SAMPLES
            if audio.ndim != 3 or audio.shape[:2] != (1, 1) or audio.shape[2] != expected:
                raise ValueError(f"Mimi decode returned unexpected shape {tuple(audio.shape)} for {stop - start} rows")
            chunks.append(audio[0, 0].detach().cpu().float())
        waveform = torch.cat(chunks, dim=0)
        if not torch.isfinite(waveform).all():
            raise ValueError("Mimi decode produced non-finite samples")
        return waveform

    decode_params = inspect.signature(model.decode).parameters
    cache_name = (
        "decoder_cache"
        if "decoder_cache" in decode_params
        else ("decoder_past_key_values" if "decoder_past_key_values" in decode_params else None)
    )
    has_padding_cache = "padding_cache" in decode_params
    has_streaming = "use_streaming" in decode_params

    step = rows if chunk_rows is None else chunk_rows
    chunks = []
    cache = None
    padding = None
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        # MimiModel.decode expects [batch, codebooks, frames].
        block = codes[start:stop].T.unsqueeze(0).contiguous()
        kwargs = {"return_dict": True}
        if chunk_rows is not None:
            if cache_name is not None:
                kwargs[cache_name] = cache
            if has_padding_cache:
                kwargs["padding_cache"] = padding
            if has_streaming:
                kwargs["use_streaming"] = True
        result = model.decode(block, **kwargs)
        if chunk_rows is not None:
            if cache_name is not None:
                cache = getattr(result, cache_name, None)
            if has_padding_cache:
                padding = getattr(result, "padding_cache", None)
        audio = result.audio_values
        expected = (stop - start) * MIMI_SAMPLES
        if audio.ndim != 3 or audio.shape[:2] != (1, 1) or audio.shape[2] != expected:
            raise ValueError(f"Mimi decode returned unexpected shape {tuple(audio.shape)} for {stop - start} rows")
        chunks.append(audio[0, 0].detach().cpu().float())
    waveform = torch.cat(chunks, dim=0)
    if not torch.isfinite(waveform).all():
        raise ValueError("Mimi decode produced non-finite samples")
    return waveform


def _build_modules_for_hf(loaded):
    """Rebuild projector, heads, and LoRA for a real frozen HF backbone (no 64 MiB stub table cap)."""
    projector = loaded["audio_proj.pt"]["weights"]
    heads = loaded["heads.pt"]["weights"]
    lora_file = loaded["lora.pt"]
    hidden = int(heads["blank"].shape[0])
    encoder_dim = int(projector["norm.weight"].shape[0])
    train_hidden = int(lora_file["train_hidden"])
    train_vocab = int(lora_file["train_vocab"])
    if hidden != train_hidden or encoder_dim != ENCODER_DIM:
        raise ValueError("saved widths do not match the adapter record")
    if train_vocab < 2:
        raise ValueError("invalid train_vocab in adapter record")
    depth_dim = int(heads["depth.in_proj.weight"].shape[0])
    if depth_dim % DEPTH_HEADS or tuple(heads["depth.in_proj.weight"].shape) != (depth_dim, hidden):
        raise ValueError("depth input projection does not match the trained width")
    depth_layers = _count_indexed(heads, "depth.blocks")
    yield_layers = _count_indexed(heads, "yield_head.layers")
    yield_inner = int(heads["yield_head.proj.weight"].shape[0])
    yield_window = int(heads["yield_head.layers.0.weight"].shape[-1])
    if yield_window < 1:
        raise ValueError("yield window must cover the current row")
    duplex = NativeDuplex(
        hidden, encoder_dim, depth_dim, depth_layers, DEPTH_HEADS,
        yield_inner, yield_layers, yield_window,
    )
    state = {f"projector.{name}": value for name, value in projector.items()}
    state.update(heads)
    duplex.load_state_dict(state)
    rank = int(lora_file["rank"])
    weights = lora_file["weights"]
    if rank == 0:
        if weights:
            raise ValueError("rank 0 LoRA must have empty weights")
        lora = None
    else:
        if int(lora_file["alpha"]) != 2 * rank:
            raise ValueError("LoRA alpha must be twice the rank")
        if tuple(weights["A"].shape) != (rank, hidden) or tuple(weights["B"].shape) != (hidden, rank):
            raise ValueError("LoRA shapes do not match the rank and hidden size")
        lora = LoRADelta(hidden, rank)
        with torch.no_grad():
            lora.A.copy_(weights["A"])
            lora.B.copy_(weights["B"])
    return duplex, lora, train_vocab


def _reject_retired_hf_config(hf_config):
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    if model_type in ("qwen3_5", "qwen3.5", "qwen35") or getattr(hf_config, "full_attention_layers", None) == 8:
        raise ValueError("refusing the retired Qwen3.5 8+24 backbone")


@torch.inference_mode()
def rollout_adapters(
    adapter_dir,
    frames,
    *,
    model_dir=None,
    mimi_dir=None,
    out_wav=None,
    out_codes=None,
    eval_jsonl=None,
    eval_conv=None,
    eval_side="a",
    eval_first_frame=0,
    eval_append=False,
    text_temperature=0.0,
    audio_temperature=0.0,
    top_k=0,
    seed=0,
    device="cpu",
    dtype="auto",
    mimi_chunk_rows=None,
    yield_threshold=0.5,
    reset_on_yield=False,
):
    """Reload the 3 adapter files, roll out 80 ms rows autoregressively, and optionally decode Mimi WAV."""
    if frames.ndim != 2 or frames.shape[1] != ENCODER_DIM or not frames.numel():
        raise ValueError(f"frames must be nonempty [rows, {ENCODER_DIM}]")
    if out_wav is not None and mimi_dir is None:
        raise ValueError("--out-wav requires --mimi")

    loaded, config = read_adapter_directory(adapter_dir)
    record = loaded["lora.pt"]
    require_backbone(record["backbone"])
    if int(record.get("frame_samples", 0)) != FRAME_SAMPLES or int(record.get("mimi_samples", 0)) != MIMI_SAMPLES:
        raise ValueError("adapter record does not use 1280 encoder samples and 1920 Mimi samples")

    if model_dir is not None:
        duplex, lora, _vocab = _build_modules_for_hf(loaded)
        duplex = duplex.to(device).eval()
        if lora is not None:
            lora = lora.to(device).eval()
        hf_model = _load_hf_backbone(model_dir, device=device, dtype=_resolve_hf_dtype(dtype, record))
        backbone = CausalHFBackboneAdapter(hf_model, lora, norm_after_sum=record.get("inkling_norm_after_sum", False))
        hf_hidden = int(backbone.embed_layer.embedding_dim)
        hf_vocab = backbone.vocab
        if hf_hidden != duplex.hidden:
            raise ValueError(f"backbone hidden {hf_hidden} does not match adapter hidden {duplex.hidden}")
        if hf_vocab != _vocab:
            raise ValueError(f"backbone vocab {hf_vocab} does not match adapter train_vocab {_vocab}")
    else:
        duplex, lora, vocab = build_modules(loaded)
        duplex = duplex.to(device).eval()
        if lora is not None:
            lora = lora.to(device).eval()
        stub = FrozenStub(duplex.hidden, vocab, identity_text=True).to(device).eval()
        backbone = StubBackboneAdapter(stub, lora)

    frames = frames.to(device=device, dtype=duplex.blank.dtype)
    gen_device = torch.device(device).type
    generator = torch.Generator(device=gen_device if gen_device in ("cpu", "cuda") else "cpu").manual_seed(seed)
    state = duplex.init_stream(batch_size=1, device=device, dtype=duplex.blank.dtype)

    text_tokens = []
    eot_probs = []
    audio_codes = []
    yield_logits = []
    yield_probs = []
    yield_rows = []

    for row_index in range(frames.shape[0]):
        step = duplex.step_row(
            backbone.step,
            backbone,
            frames[row_index : row_index + 1],
            state,
            text_temperature=text_temperature,
            text_top_k=top_k,
            audio_temperature=audio_temperature,
            audio_top_k=top_k,
            generator=generator,
        )
        if not (
            torch.isfinite(step["text_logits"]).all()
            and torch.isfinite(step["audio_logits"]).all()
            and torch.isfinite(step["yield_logit"]).all()
        ):
            raise ValueError(f"non-finite logits at row {row_index}")
        token = int(step["text_token"][0].item())
        eot_p = float(step["eot_prob"][0].item())
        codes = step["audio_codes"][0].detach().cpu()
        y_logit = float(step["yield_logit"][0].item())
        y_prob = float(step["yield_prob"][0].item())
        text_tokens.append(token)
        eot_probs.append(eot_p)
        audio_codes.append(codes)
        yield_logits.append(y_logit)
        yield_probs.append(y_prob)
        if reset_on_yield and y_prob >= yield_threshold:
            yield_rows.append(row_index)
            state["prev_text"].fill_(-1)
            state["prev_codes"] = torch.zeros_like(state["prev_codes"])

    codes_tensor = torch.stack(audio_codes, dim=0)
    if out_codes is not None:
        out_codes = Path(out_codes)
        out_codes.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_codes.parent) as temp:
            tmp = Path(temp) / "codes.pt"
            torch.save(
                {
                    "backbone": record["backbone"],
                    "layout": config["layout"],
                    "rows": int(codes_tensor.shape[0]),
                    "codes": codes_tensor,
                    "text_tokens": text_tokens,
                    "yield_logits": yield_logits,
                    "yield_probs": yield_probs,
                },
                tmp,
            )
            tmp.replace(out_codes)

    result = {
        "ok": True,
        "backbone": record["backbone"],
        "layout": config["layout"],
        "backbone_mode": backbone.mode,
        "backbone_dtype": str(backbone.dtype).replace("torch.", ""),
        "published_hidden": config["hidden"],
        "train_hidden": int(record["train_hidden"]),
        "files": list(ADAPTER_FILES),
        "rows": int(frames.shape[0]),
        "audio_codes_shape": list(codes_tensor.shape),
        "text_tokens": text_tokens,
        "yield_rows": yield_rows,
        "max_eot_prob": max(eot_probs),
        "min_eot_prob": min(eot_probs),
        "max_yield_prob": max(yield_probs),
        "min_yield_prob": min(yield_probs),
        "finite": True,
        "mimi_decoded": False,
    }
    if eval_jsonl is not None:
        conv_id = eval_conv or "rollout"
        result["eval_jsonl_bytes"] = write_real_eval_jsonl(
            eval_jsonl, conv_id, eval_side, eot_probs, yield_probs,
            first_frame=eval_first_frame, append=eval_append,
        )
        result["eval_jsonl_path"] = str(eval_jsonl)
        result["eval_conv"] = conv_id
        result["eval_side"] = eval_side

    if mimi_dir is not None:
        from transformers import MimiModel

        mimi = MimiModel.from_pretrained(mimi_dir, local_files_only=True, use_cache=True).to(device).eval()
        if not yield_rows:
            waveform = decode_mimi_stream(mimi, codes_tensor, chunk_rows=mimi_chunk_rows)
        else:
            # Match step_audio: a yielded row is silent and clears Mimi's history.
            if mimi_chunk_rows is not None and mimi_chunk_rows < 1:
                raise ValueError("chunk_rows must be None or positive")
            waveform = torch.zeros(len(codes_tensor) * MIMI_SAMPLES, dtype=torch.float32)
            start = 0
            for stop in [*yield_rows, len(codes_tensor)]:
                if start < stop:
                    waveform[start * MIMI_SAMPLES:stop * MIMI_SAMPLES] = decode_mimi_stream(
                        mimi, codes_tensor[start:stop], chunk_rows=mimi_chunk_rows,
                    )
                start = stop + 1
        result["mimi_decoded"] = True
        result["wav_samples"] = int(waveform.numel())
        result["wav_rate"] = MIMI_RATE
        result["wav_rms"] = float(waveform.pow(2).mean().sqrt().item())
        result["wav_peak"] = float(waveform.abs().max().item())
        if out_wav is not None:
            result["wav_bytes"] = write_wav_mono(out_wav, waveform, rate=MIMI_RATE)
            result["wav_path"] = str(out_wav)
    return result


def _pcm16_b64_to_tensor(pcm16_b64):
    raw = base64.b64decode(pcm16_b64, validate=True)
    if len(raw) != MIMI_SAMPLES * 2:
        raise ValueError(f"expected {MIMI_SAMPLES * 2} PCM16 bytes per 80 ms row, got {len(raw)}")
    buf = array("h")
    buf.frombytes(raw)
    if sys.byteorder == "big":
        buf.byteswap()
    return torch.tensor(buf, dtype=torch.float32) / 32768.0


def _tensor_to_pcm16_b64(samples):
    if samples.ndim != 1 or samples.shape[0] != MIMI_SAMPLES:
        raise ValueError(f"expected {MIMI_SAMPLES} output samples, got {tuple(samples.shape)}")
    clipped = samples.detach().cpu().float().clamp(-1.0, 1.0)
    pcm16 = (clipped * 32767.0).round().to(torch.int16).tolist()
    buf = array("h", pcm16)
    if sys.byteorder == "big":
        buf.byteswap()
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _fallback_causal_frame(pcm_24k):
    """Deterministic causal 1024-d summary when running --serve without a Mimi checkpoint."""
    x = pcm_24k.view(1, 1, MIMI_SAMPLES)
    pooled = F.interpolate(x, size=ENCODER_DIM, mode="linear", align_corners=False)
    return pooled.view(1, ENCODER_DIM)


class NativeDuplexSession:
    """Stateful 80 ms audio-in -> audio-out streaming session for live browser/CLI playback."""

    def __init__(
        self,
        adapter_dir,
        *,
        model_dir=None,
        mimi_dir=None,
        mimi_model=None,
        device="cpu",
        dtype="auto",
        seed=0,
        text_temperature=0.0,
        audio_temperature=0.0,
        top_k=0,
        yield_threshold=0.5,
        reset_on_yield=True,
    ):
        loaded, config = read_adapter_directory(adapter_dir)
        record = loaded["lora.pt"]
        require_backbone(record["backbone"])
        if int(record.get("frame_samples", 0)) != FRAME_SAMPLES or int(record.get("mimi_samples", 0)) != MIMI_SAMPLES:
            raise ValueError("adapter record does not use 1280 encoder samples and 1920 Mimi samples")

        self.backbone_name = record["backbone"]
        self.layout = config["layout"]
        self.published_hidden = config["hidden"]
        self.train_hidden = int(record["train_hidden"])
        self.device = device
        self.seed = seed
        self.text_temperature = text_temperature
        self.audio_temperature = audio_temperature
        self.top_k = top_k
        self.yield_threshold = yield_threshold
        self.reset_on_yield = reset_on_yield

        if model_dir is not None:
            duplex, lora, _vocab = _build_modules_for_hf(loaded)
            duplex = duplex.to(device).eval()
            if lora is not None:
                lora = lora.to(device).eval()
            hf_model = _load_hf_backbone(model_dir, device=device, dtype=_resolve_hf_dtype(dtype, record))
            self.backbone = CausalHFBackboneAdapter(hf_model, lora, norm_after_sum=record.get("inkling_norm_after_sum", False))
            if int(self.backbone.embed_layer.embedding_dim) != duplex.hidden or self.backbone.vocab != _vocab:
                raise ValueError("HF backbone dimensions do not match adapter record")
        else:
            duplex, lora, vocab = build_modules(loaded)
            duplex = duplex.to(device).eval()
            if lora is not None:
                lora = lora.to(device).eval()
            stub = FrozenStub(duplex.hidden, vocab, identity_text=True).to(device).eval()
            self.backbone = StubBackboneAdapter(stub, lora)

        self.duplex = duplex
        self.mimi_encoder = None
        self.mimi_decoder = None
        if mimi_model is not None:
            self.mimi_encoder = StreamingMimiEncoder(mimi_model, num_quantizers=CODEBOOKS)
            self.mimi_decoder = StreamingMimiDecoder(mimi_model)
        elif mimi_dir is not None:
            from transformers import MimiModel

            mimi = MimiModel.from_pretrained(mimi_dir, local_files_only=True, use_cache=True).to(device).eval()
            self.mimi_encoder = StreamingMimiEncoder(mimi, num_quantizers=CODEBOOKS)
            self.mimi_decoder = StreamingMimiDecoder(mimi)

        self.reset()

    def reset(self):
        gen_device = torch.device(self.device).type
        self.generator = torch.Generator(device=gen_device if gen_device in ("cpu", "cuda") else "cpu").manual_seed(self.seed)
        self.state = self.duplex.init_stream(batch_size=1, device=self.device, dtype=self.duplex.blank.dtype)
        if hasattr(self.backbone, "reset"):
            self.backbone.reset()
        if self.mimi_encoder is not None:
            self.mimi_encoder.reset()
        if self.mimi_decoder is not None:
            self.mimi_decoder.reset()
        self.row_index = 0

    @torch.inference_mode()
    def step_audio(self, pcm_24k, *, yield_threshold=None, reset_on_yield=None):
        t0 = time.perf_counter()
        if pcm_24k.ndim != 1 or pcm_24k.shape[0] != MIMI_SAMPLES:
            raise ValueError(f"pcm_24k must be 1D with {MIMI_SAMPLES} samples")
        if not torch.isfinite(pcm_24k).all():
            raise ValueError("input PCM contains non-finite samples")
        if self.mimi_encoder is not None:
            frame = self.mimi_encoder.encode_row(pcm_24k)
        else:
            frame = _fallback_causal_frame(pcm_24k)
        frame = frame.to(device=self.device, dtype=self.duplex.blank.dtype)
        step = self.duplex.step_row(
            self.backbone.step,
            self.backbone,
            frame,
            self.state,
            text_temperature=self.text_temperature,
            text_top_k=self.top_k,
            audio_temperature=self.audio_temperature,
            audio_top_k=self.top_k,
            generator=self.generator,
        )
        if not (
            torch.isfinite(step["text_logits"]).all()
            and torch.isfinite(step["audio_logits"]).all()
            and torch.isfinite(step["yield_logit"]).all()
        ):
            raise ValueError(f"non-finite logits at row {self.row_index}")

        token = int(step["text_token"][0].item())
        eot_prob = float(step["eot_prob"][0].item())
        codes = step["audio_codes"][0].detach().cpu()
        y_prob = float(step["yield_prob"][0].item())
        y_thresh = self.yield_threshold if yield_threshold is None else float(yield_threshold)
        do_reset = self.reset_on_yield if reset_on_yield is None else bool(reset_on_yield)
        yielded = bool(do_reset and y_prob >= y_thresh)

        if yielded:
            self.state["prev_text"].fill_(-1)
            self.state["prev_codes"] = torch.zeros_like(self.state["prev_codes"])
            if self.mimi_decoder is not None:
                self.mimi_decoder.reset()
            out_pcm = torch.zeros(MIMI_SAMPLES, dtype=torch.float32)
            mimi_decoded = False
        elif self.mimi_decoder is not None:
            out_pcm = self.mimi_decoder.decode_row(codes)
            mimi_decoded = True
        else:
            out_pcm = torch.zeros(MIMI_SAMPLES, dtype=torch.float32)
            mimi_decoded = False

        row = self.row_index
        self.row_index += 1
        step_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "row": row,
            "text_token": token,
            "eot_prob": eot_prob,
            "audio_codes": [int(v) for v in codes.tolist()],
            "yield_prob": y_prob,
            "yielded": yielded,
            "mimi_decoded": mimi_decoded,
            "out_rms": float(out_pcm.pow(2).mean().sqrt().item()),
            "step_ms": round(step_ms, 2),
            "pcm_out": out_pcm,
        }


def _percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * q)))
    return float(ordered[idx])


@torch.inference_mode()
def rollout_wav(
    adapter_dir,
    in_wav,
    *,
    in_channel=None,
    max_rows=None,
    model_dir=None,
    mimi_dir=None,
    mimi_model=None,
    out_wav=None,
    stereo_out=False,
    out_codes=None,
    eval_jsonl=None,
    eval_conv=None,
    eval_side="a",
    eval_first_frame=0,
    eval_append=False,
    text_temperature=0.0,
    audio_temperature=0.0,
    top_k=0,
    seed=0,
    device="cpu",
    dtype="auto",
    yield_threshold=0.5,
    reset_on_yield=False,
):
    """Stream a raw 16 kHz or 24 kHz caller WAV causally row-by-row through NativeDuplexSession."""
    if stereo_out and out_wav is None:
        raise ValueError("--stereo-out requires --out-wav")
    if out_wav is not None and mimi_dir is None and mimi_model is None:
        raise ValueError("--out-wav requires --mimi")
    caller_rows, input_rate = read_wav_caller_24k(in_wav, channel=in_channel, caller_side=eval_side)
    if max_rows is not None:
        caller_rows = caller_rows[:max_rows]
    session = NativeDuplexSession(
        adapter_dir,
        model_dir=model_dir,
        mimi_dir=mimi_dir,
        mimi_model=mimi_model,
        device=device,
        dtype=dtype,
        seed=seed,
        text_temperature=text_temperature,
        audio_temperature=audio_temperature,
        top_k=top_k,
        yield_threshold=yield_threshold,
        reset_on_yield=reset_on_yield,
    )
    text_tokens = []
    eot_probs = []
    yield_probs = []
    yield_rows = []
    audio_codes = []
    out_chunks = []
    step_times = []
    for row_idx in range(caller_rows.shape[0]):
        out = session.step_audio(caller_rows[row_idx])
        text_tokens.append(out["text_token"])
        eot_probs.append(out["eot_prob"])
        yield_probs.append(out["yield_prob"])
        if out["yielded"]:
            yield_rows.append(row_idx)
        audio_codes.append(torch.tensor(out["audio_codes"], dtype=torch.long))
        out_chunks.append(out["pcm_out"])
        step_times.append(out["step_ms"])

    codes_tensor = torch.stack(audio_codes, dim=0)
    asst_pcm = torch.cat(out_chunks, dim=0)
    caller_pcm = caller_rows.reshape(-1).detach().cpu().float()
    if out_codes is not None:
        out_codes = Path(out_codes)
        out_codes.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_codes.parent) as temp:
            tmp = Path(temp) / "codes.pt"
            torch.save(
                {
                    "backbone": session.backbone_name,
                    "layout": session.layout,
                    "rows": int(codes_tensor.shape[0]),
                    "codes": codes_tensor,
                    "text_tokens": text_tokens,
                    "eot_probs": eot_probs,
                    "yield_probs": yield_probs,
                },
                tmp,
            )
            tmp.replace(out_codes)

    result = {
        "ok": True,
        "mode": "wav_stream",
        "backbone": session.backbone_name,
        "layout": session.layout,
        "backbone_mode": session.backbone.mode,
        "backbone_dtype": str(session.backbone.dtype).replace("torch.", ""),
        "published_hidden": session.published_hidden,
        "train_hidden": session.train_hidden,
        "files": list(ADAPTER_FILES),
        "input_rate": input_rate,
        "rows": int(caller_rows.shape[0]),
        "row_ms_p50": round(_percentile(step_times, 0.5), 2),
        "row_ms_p95": round(_percentile(step_times, 0.95), 2),
        "audio_codes_shape": list(codes_tensor.shape),
        "yield_rows": yield_rows,
        "max_eot_prob": max(eot_probs),
        "min_eot_prob": min(eot_probs),
        "max_yield_prob": max(yield_probs),
        "min_yield_prob": min(yield_probs),
        "finite": True,
        "mimi_decoded": session.mimi_decoder is not None,
    }
    if session.mimi_decoder is not None:
        result["wav_samples"] = int(asst_pcm.numel())
        result["wav_rate"] = MIMI_RATE
        result["wav_rms"] = float(asst_pcm.pow(2).mean().sqrt().item())
        result["wav_peak"] = float(asst_pcm.abs().max().item())
        if out_wav is not None:
            if stereo_out:
                result["wav_bytes"] = write_wav_stereo(out_wav, caller_pcm, asst_pcm, rate=MIMI_RATE)
                result["wav_channels"] = 2
            else:
                result["wav_bytes"] = write_wav_mono(out_wav, asst_pcm, rate=MIMI_RATE)
                result["wav_channels"] = 1
            result["wav_path"] = str(out_wav)
    if eval_jsonl is not None:
        conv_id = eval_conv or Path(in_wav).stem
        result["eval_jsonl_bytes"] = write_real_eval_jsonl(
            eval_jsonl, conv_id, eval_side, eot_probs, yield_probs,
            first_frame=eval_first_frame, append=eval_append,
        )
        result["eval_jsonl_path"] = str(eval_jsonl)
        result["eval_conv"] = conv_id
        result["eval_side"] = eval_side
    return result


def serve_stdio(session):
    """Run an NDJSON 80 ms streaming worker over stdin/stdout (zero open network ports)."""
    ready = {
        "ready": True,
        "backbone": session.backbone_name,
        "layout": session.layout,
        "backbone_mode": session.backbone.mode,
        "backbone_dtype": str(session.backbone.dtype).replace("torch.", ""),
        "mimi_loaded": session.mimi_decoder is not None,
        "rate": MIMI_RATE,
        "row_samples": MIMI_SAMPLES,
    }
    sys.stdout.write(json.dumps(ready) + "\n")
    sys.stdout.flush()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            cmd = req.get("cmd")
            if cmd == "ping":
                resp = {"ok": True, "pong": True}
            elif cmd == "reset":
                session.reset()
                resp = {"ok": True, "reset": True}
            elif cmd == "step":
                pcm = _pcm16_b64_to_tensor(req["pcm16_b64"])
                out = session.step_audio(
                    pcm,
                    yield_threshold=req.get("yield_threshold"),
                    reset_on_yield=req.get("reset_on_yield"),
                )
                out_pcm = out.pop("pcm_out")
                out["pcm16_b64"] = _tensor_to_pcm16_b64(out_pcm)
                resp = out
            elif cmd == "quit":
                sys.stdout.write(json.dumps({"ok": True, "bye": True}) + "\n")
                sys.stdout.flush()
                return
            else:
                resp = {"ok": False, "error": f"unknown command {cmd!r}"}
        except Exception as exc:
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


MAX_HTTP_STEP_BYTES = 16 * 1024
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def serve_http(session, host="127.0.0.1", port=4197):
    """Serve stateful 80 ms audio-in -> audio-out rows over loopback-only HTTP."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"refusing non-loopback host {host!r}; use 127.0.0.1 or localhost")
    lock = threading.Lock()
    status_payload = {
        "configured": True,
        "ready": True,
        "backbone": session.backbone_name,
        "layout": session.layout,
        "backbone_mode": session.backbone.mode,
        "backbone_dtype": str(session.backbone.dtype).replace("torch.", ""),
        "mimi_loaded": session.mimi_decoder is not None,
        "rate": MIMI_RATE,
        "row_samples": MIMI_SAMPLES,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def _send_json(self, code, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/status":
                self._send_json(200, status_payload)
                return
            if self.path in ("/reset", "/step"):
                self._send_json(405, {"ok": False, "error": "Method not allowed"})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self):
            if self.path == "/reset":
                with lock:
                    session.reset()
                self._send_json(200, {"ok": True, "reset": True})
                return
            if self.path != "/step":
                self._send_json(404, {"ok": False, "error": "Not found"})
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(415, {"ok": False, "error": "Expected application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return
            if length <= 0 or length > MAX_HTTP_STEP_BYTES:
                self._send_json(413 if length > MAX_HTTP_STEP_BYTES else 400, {"ok": False, "error": "Invalid payload size"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Expected JSON object")
                pcm_b64 = body.get("pcm16_b64")
                if not isinstance(pcm_b64, str) or not pcm_b64:
                    raise ValueError("Missing pcm16_b64")
                yt = body.get("yield_threshold")
                if yt is not None:
                    if isinstance(yt, bool) or not isinstance(yt, (int, float)) or not (0.0 <= float(yt) <= 1.0):
                        raise ValueError("Invalid yield_threshold")
                roy = body.get("reset_on_yield")
                if roy is not None and not isinstance(roy, bool):
                    raise ValueError("Invalid reset_on_yield")
                pcm = _pcm16_b64_to_tensor(pcm_b64)
                with lock:
                    out = session.step_audio(pcm, yield_threshold=yt, reset_on_yield=roy)
                out_pcm = out.pop("pcm_out")
                out["pcm16_b64"] = _tensor_to_pcm16_b64(out_pcm)
                self._send_json(200, out)
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    actual_port = server.server_address[1]
    sys.stdout.write(json.dumps({**status_payload, "host": host, "port": actual_port}) + "\n")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapters", type=Path, help="directory containing only lora.pt, audio_proj.pt, heads.pt")
    parser.add_argument("--shard", type=Path, help="aligned EmiliaDuplex shard with caller encoder frames")
    parser.add_argument("--in-wav", type=Path, help="raw 16 kHz or 24 kHz mono/stereo PCM16 caller WAV to stream row-by-row")
    parser.add_argument("--in-channel", type=int, help="override caller channel for --in-wav (default: caller side for stereo, 0 for mono)")
    parser.add_argument("--assistant", choices=("a", "b"), default="b")
    parser.add_argument("--rows", type=int, help="number of 80 ms rows (default: all shard/WAV rows, or 4 without input)")
    parser.add_argument("--model", type=Path, help="optional local Hugging Face frozen causal backbone directory")
    parser.add_argument("--mimi", type=Path, help="optional local kyutai/mimi checkpoint directory for 24 kHz WAV encode/decode")
    parser.add_argument("--out-wav", type=Path, help="optional output path for 24 kHz PCM16 WAV (requires --mimi)")
    parser.add_argument("--stereo-out", action="store_true", help="with --in-wav --out-wav, write stereo (ch0=caller, ch1=assistant)")
    parser.add_argument("--out-codes", type=Path, help="optional output path for rolled-out codes and trace .pt")
    parser.add_argument("--eval-jsonl", type=Path, help="optional output path for eval/real-eval.ts score JSONL predictions")
    parser.add_argument("--conv", help="conversation ID for --eval-jsonl (defaults to shard conv or --in-wav stem)")
    parser.add_argument("--eval-side", choices=("a", "b"),
                        help="caller side for shards, automatic stereo input and --eval-jsonl (default: opposite of --assistant)")
    parser.add_argument("--first-frame", type=int, help="starting 80 ms frame index for --eval-jsonl (defaults to shard first_frame or 0)")
    parser.add_argument("--eval-append", action="store_true", help="append sparse rows to --eval-jsonl instead of overwriting")
    parser.add_argument("--text-temp", type=float, default=0.0)
    parser.add_argument("--audio-temp", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mimi-chunk-rows", type=int, default=0,
                        help="Mimi decode chunk size in rows (0 = continuous causal pass; >=1 = click-free streaming)")
    parser.add_argument("--yield-threshold", type=float, default=0.5)
    parser.add_argument("--reset-on-yield", action="store_true")
    parser.add_argument("--serve", action="store_true",
                        help="run a loopback-only HTTP 80 ms streaming server for sagas/live-voice/app/serve.ts")
    parser.add_argument("--serve-stdio", action="store_true",
                        help="run a persistent 80 ms NDJSON stdio worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4197)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto",
                        help="HF backbone dtype ('auto' matches adapter record or checkpoint native dtype)")
    args = parser.parse_args(argv)

    if args.serve and args.serve_stdio:
        parser.error("pass only one of --serve or --serve-stdio")
    if args.stereo_out and (args.in_wav is None or args.out_wav is None):
        parser.error("--stereo-out requires --in-wav and --out-wav")
    if args.serve or args.serve_stdio:
        if args.shard is not None or args.in_wav is not None or args.out_wav is not None or args.out_codes is not None or args.eval_jsonl is not None:
            parser.error("--serve/--serve-stdio does not accept --shard, --in-wav, --out-wav, --out-codes, or --eval-jsonl")
        if args.device == "cpu":
            torch.set_num_threads(1)
            torch.backends.mkldnn.enabled = False
        session = NativeDuplexSession(
            args.adapters,
            model_dir=args.model,
            mimi_dir=args.mimi,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
            text_temperature=args.text_temp,
            audio_temperature=args.audio_temp,
            top_k=args.top_k,
            yield_threshold=args.yield_threshold,
            reset_on_yield=True,
        )
        if args.serve_stdio:
            serve_stdio(session)
        else:
            serve_http(session, host=args.host, port=args.port)
        return

    if args.shard is not None and args.in_wav is not None:
        parser.error("pass only one of --shard or --in-wav")
    if args.in_channel is not None and args.in_channel < 0:
        parser.error("--in-channel must be nonnegative")
    if args.first_frame is not None and args.first_frame < 0:
        parser.error("--first-frame must be nonnegative")
    if args.rows is not None and args.rows < 1:
        parser.error("--rows must be positive")
    if args.mimi_chunk_rows < 0:
        parser.error("--mimi-chunk-rows must be nonnegative")
    if args.out_wav is not None and args.mimi is None:
        parser.error("--out-wav requires --mimi")

    default_eval_side = "a" if args.assistant == "b" else "b"
    eval_side = args.eval_side or default_eval_side

    if args.in_wav is not None:
        receipt = rollout_wav(
            args.adapters,
            args.in_wav,
            in_channel=args.in_channel,
            max_rows=args.rows,
            model_dir=args.model,
            mimi_dir=args.mimi,
            out_wav=args.out_wav,
            stereo_out=args.stereo_out,
            out_codes=args.out_codes,
            eval_jsonl=args.eval_jsonl,
            eval_conv=args.conv,
            eval_side=eval_side,
            eval_first_frame=0 if args.first_frame is None else args.first_frame,
            eval_append=args.eval_append,
            text_temperature=args.text_temp,
            audio_temperature=args.audio_temp,
            top_k=args.top_k,
            seed=args.seed,
            device=args.device,
            dtype=args.dtype,
            yield_threshold=args.yield_threshold,
            reset_on_yield=args.reset_on_yield,
        )
        print(json.dumps(receipt))
        return

    shard_meta = {"conv": "rollout", "first_frame": 0}
    if args.shard is not None:
        caller = "ab".index(eval_side)
        frames, shard_meta = load_caller_frames_with_meta(args.shard, assistant=1 - caller, device=args.device)
        if args.rows is not None:
            frames = frames[: args.rows]
    else:
        rows = 4 if args.rows is None else args.rows
        frames = torch.zeros(rows, ENCODER_DIM, dtype=torch.float32)

    receipt = rollout_adapters(
        args.adapters,
        frames,
        model_dir=args.model,
        mimi_dir=args.mimi,
        out_wav=args.out_wav,
        out_codes=args.out_codes,
        eval_jsonl=args.eval_jsonl,
        eval_conv=args.conv or shard_meta["conv"],
        eval_side=eval_side,
        eval_first_frame=shard_meta["first_frame"] if args.first_frame is None else args.first_frame,
        eval_append=args.eval_append,
        text_temperature=args.text_temp,
        audio_temperature=args.audio_temp,
        top_k=args.top_k,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        mimi_chunk_rows=None if args.mimi_chunk_rows == 0 else args.mimi_chunk_rows,
        yield_threshold=args.yield_threshold,
        reset_on_yield=args.reset_on_yield,
    )
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
