# SPDX-License-Identifier: MIT
"""Causal text and audio training heads for a text backbone."""

import json

import torch
from torch import nn
from torch.nn import functional as F


def causal_config(config):
    # Transformers registers Inkling's causal LM and its model.llm.* weight
    # converters on the text config, not the multimodal checkpoint wrapper.
    if getattr(config, "model_type", None) == "inkling2_loop":
        return config.get_text_config()
    return config


class FrozenRowInput:
    """Keep the text lookup and the final voice row in the same space as the browser."""

    def __init__(self, model, norm_after_sum=None):
        self.layer = model.get_input_embeddings()
        config = causal_config(getattr(model, "config", None))
        inkling = getattr(config, "model_type", None) == "inkling2_loop_text"
        self.norm_after_sum = inkling if norm_after_sum is None else norm_after_sum
        if self.norm_after_sum and (not inkling or not callable(getattr(self.layer, "embed_norm", None))):
            raise ValueError("this adapter requires Inkling's embedding normalization")

    def lookup(self, ids):
        # Inkling's embedding module includes embed_norm. Defer it until after
        # the caller projection and previous audio codes have been added.
        if self.norm_after_sum:
            return F.embedding(ids, self.layer.weight).float()
        return self.layer(ids).float()

    def prepare(self, rows):
        if self.norm_after_sum:
            rows = self.layer.embed_norm(rows.float())
        return rows.to(self.layer.weight.dtype)


def output_vocab(token_embedding, lm_head):
    """The blank follows the last logit, not Inkling's padded input table."""
    vocab = int(lm_head.out_features)
    if vocab > token_embedding.num_embeddings:
        raise ValueError("duplex output tokens must fit the input embedding table")
    return vocab


def text_logits(model, lm_head, hidden):
    logits = lm_head(hidden).float()
    # Calling the head directly bypasses Inkling's final logit softcap.
    softcap = getattr(model, "logit_softcap", None)
    return softcap(logits) if callable(softcap) else logits


class DuplexHeads(nn.Module):
    """Use current user audio and the assistant's previous row as inputs.

    The caller supplies a causal backbone that maps row embeddings to hidden states.
    Codes and optional continuous features are ordered by batch, row, and speaker.
    Text IDs are for the assistant channel, with -1 on rows without a text token.
    """

    def __init__(self, token_embedding, lm_head, audio_vocab, codebooks, mode, feature_dim=None):
        super().__init__()
        if mode not in ("discrete", "continuous", "hybrid"):
            raise ValueError(f"unknown duplex input mode: {mode}")
        if mode != "discrete" and not feature_dim:
            raise ValueError("continuous input requires a feature dimension")
        self.mode = mode
        self.token_embedding = token_embedding
        self.lm_head = lm_head
        self.text_vocab = output_vocab(token_embedding, lm_head)
        self.audio_vocab = audio_vocab
        hidden = token_embedding.embedding_dim
        self.blank_input = nn.Parameter(torch.zeros(hidden))
        self.blank_output = nn.Linear(hidden, 1)
        self.adapter = nn.Sequential(nn.Linear(hidden, max(1, hidden // 4)), nn.GELU(),
                                     nn.Linear(max(1, hidden // 4), hidden))
        self.discrete = nn.ModuleList(
            nn.ModuleList(nn.Embedding(audio_vocab, hidden) for _ in range(codebooks))
            for _ in range(2)
        ) if mode != "continuous" else None
        self.continuous = nn.ModuleList(
            nn.Linear(feature_dim, hidden, bias=False) for _ in range(2)
        ) if mode != "discrete" else None
        self.depth_tokens = nn.Embedding(audio_vocab, hidden)
        self.depth_step = nn.GRUCell(hidden, hidden)
        self.depth_heads = nn.ModuleList(nn.Linear(hidden, audio_vocab) for _ in range(codebooks))

    @staticmethod
    def previous(rows, start):
        return torch.cat((start.expand_as(rows[:, :1]), rows[:, :-1]), dim=1)

    def forward(self, backbone, codes, text, assistant, features=None):
        if assistant not in (0, 1):
            raise ValueError("assistant channel must be 0 or 1")
        if features is None and self.mode == "continuous":
            raise ValueError("continuous rows are required")
        if features is not None and self.continuous is None:
            raise ValueError("discrete input mode does not take continuous rows")

        text = self.previous(text, text.new_full((), -1))
        embeddings = self.token_embedding(text.clamp_min(0))
        rows = torch.where(text[..., None] < 0, self.blank_input, embeddings)
        if self.discrete is not None:
            user, reply = (
                sum(table(codes[:, :, speaker, index]) for index, table in enumerate(tables))
                for speaker, tables in zip((1 - assistant, assistant), self.discrete)
            )
            rows = rows + user + self.previous(reply, torch.zeros_like(reply[:, :1]))
        if features is not None:
            user = self.continuous[0](features[:, :, 1 - assistant])
            reply = self.continuous[1](features[:, :, assistant])
            rows = rows + user + self.previous(reply, torch.zeros_like(reply[:, :1]))

        hidden = backbone(rows, token_ids=text)
        hidden = hidden + self.adapter(hidden)
        text_logits = torch.cat((self.lm_head(hidden), self.blank_output(hidden)), dim=-1)

        # Within a row, each head sees only the earlier assistant codebooks.
        targets = codes[:, :, assistant].flatten(0, 1)
        state = hidden.flatten(0, 1)
        depth_logits = []
        for index, head in enumerate(self.depth_heads):
            if index:
                state = self.depth_step(self.depth_tokens(targets[:, index - 1]), state)
            depth_logits.append(head(state).reshape(*hidden.shape[:2], self.audio_vocab))
        return text_logits, torch.stack(depth_logits, dim=2)

    def loss(self, text_logits, audio_logits, codes, text):
        text = text.masked_fill(text == -1, self.text_vocab)
        return (F.cross_entropy(text_logits.flatten(0, 1).float(), text.flatten())
                + F.cross_entropy(audio_logits.reshape(-1, self.audio_vocab).float(), codes.flatten()))


# Locked single-model row. Qwen3.5's 8 full + 24 linear layout is not a backbone here.
ENCODER_DIM = 1024
FRAME_SAMPLES = 1280
SAMPLE_RATE = 16000
MIMI_SAMPLES = 1920
MIMI_RATE = 24000
CODEBOOKS = 8
AUDIO_VOCAB = 2048
ROW_HZ = 12.5
ADAPTER_FILES = ("lora.pt", "audio_proj.pt", "heads.pt")
# Moshi depth stack counted in codec/weights.json. It stays in the codec pack.
PUBLISHED_DEPTH_DIM = 1024
PUBLISHED_DEPTH_LAYERS = 6
PUBLISHED_DEPTH_PARAMS = 616_574_976

BACKBONES = {
    "inkling": {
        "hidden": 2304,
        "vocab": 201024,
        "eos": 200006,
        "visits": 48,
        "layout": "48-visit-loop",
        "schedule": "layers 0-5, then 6-17 three times, then 18-23",
    },
    "qwen4": {
        "hidden": 2048,
        "vocab": 248320,
        "layers": 40,
        "gdn": 30,
        "qsa": 10,
        "layout": "30-gdn+10-qsa",
        "schedule": "40 layers, 30 Gated DeltaNet and 10 sparse attention",
    },
}


def ple_kwargs(model, token_ids):
    """Qwen 4 per-layer embeddings read token ids, which mixed voice rows no longer match exactly.

    Pass the row's text id, and EOS on blank rows (-1). EOS is also how Qwen 4 marks rows without text context.
    Backbones without PLE get no extra argument.
    """
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    if not getattr(config, "ple_layer_ids", None):
        return {}
    if token_ids is None:
        raise ValueError("this backbone has per-layer embeddings; pass the row token ids")
    eos = config.eos_token_id
    eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    return {"ple_input_ids": token_ids.masked_fill(token_ids < 0, eos)}


def require_backbone(name):
    """Return the published Inkling or Qwen 4 shape. Refuse the retired 8+24 layout."""
    if name in ("qwen3.5", "qwen35", "qwen3_5"):
        raise ValueError("Qwen3.5 8+24 is not a voice backbone")
    try:
        config = BACKBONES[name]
    except KeyError:
        raise ValueError("backbone must be inkling or qwen4") from None
    if "8+24" in config["layout"] or config.get("full_attention_layers") == 8:
        raise ValueError("refusing the retired Qwen3.5 layout")
    return config


def audio_projector_params(hidden, encoder_dim=ENCODER_DIM):
    """LayerNorm(1024), Linear(1024 → H), GELU, Linear(H → H), with both biases."""
    return hidden * hidden + (encoder_dim + 2) * hidden + 2 * encoder_dim


class AudioProjector(nn.Module):
    """Map one frozen encoder frame onto the backbone. Starts at zero."""

    def __init__(self, hidden, encoder_dim=ENCODER_DIM):
        super().__init__()
        self.norm = nn.LayerNorm(encoder_dim)
        self.up = nn.Linear(encoder_dim, hidden)
        self.down = nn.Linear(hidden, hidden)
        # Only zero the output projection so step 0 starts at zero without trapping up/norm at 0 grad.
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, frames):
        return self.down(F.gelu(self.up(self.norm(frames))))


class CausalYieldHead(nn.Module):
    """Barge-in head. Reads the encoder frame and the backbone state. Last layer starts at zero."""

    def __init__(self, hidden, encoder_dim, inner, layers, window):
        super().__init__()
        if layers < 1 or window < 1:
            raise ValueError("yield head needs a positive depth and window")
        self.proj = nn.Linear(encoder_dim + hidden, inner)
        self.layers = nn.ModuleList(
            nn.Conv1d(inner, inner, window, padding=window - 1) for _ in range(layers)
        )
        self.out = nn.Linear(inner, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, frames, hidden):
        width = frames.shape[1]
        state = F.gelu(self.proj(torch.cat((frames, hidden), dim=-1))).transpose(1, 2)
        for conv in self.layers:
            # Conv padding is symmetric. Dropping the right side leaves only the past and now.
            state = F.gelu(conv(state)[..., :width])
        return self.out(state.transpose(1, 2)).squeeze(-1)

    def init_state(self, batch_size, device=None, dtype=None):
        """Zero-initialized O(1) causal Conv1d history buffers matching left-padded forward()."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        ref = self.proj.weight
        device = ref.device if device is None else device
        dtype = ref.dtype if dtype is None else dtype
        inner = self.proj.out_features
        return [
            torch.zeros(batch_size, inner, conv.kernel_size[0], device=device, dtype=dtype)
            for conv in self.layers
        ]

    def step(self, frame, hidden, state):
        """Advance one 80 ms row in O(1) time. Updates state buffers in place."""
        if frame.ndim != 2 or hidden.ndim != 2 or frame.shape[0] != hidden.shape[0]:
            raise ValueError("yield step expects [batch, encoder_dim] and [batch, hidden]")
        if len(state) != len(self.layers):
            raise ValueError("yield state depth does not match causal conv layers")
        x = F.gelu(self.proj(torch.cat((frame, hidden), dim=-1)))
        for index, conv in enumerate(self.layers):
            buf = state[index]
            window = conv.kernel_size[0]
            if buf.shape != (x.shape[0], x.shape[1], window):
                raise ValueError("yield state buffer shape does not match layer width/window")
            buf = x.unsqueeze(-1) if window == 1 else torch.cat((buf[:, :, 1:], x.unsqueeze(-1)), dim=-1)
            state[index] = buf
            x = F.gelu(F.conv1d(buf, conv.weight, conv.bias)).squeeze(-1)
        return self.out(x).squeeze(-1)


class DepthBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, tokens):
        size = tokens.shape[1]
        # True future positions are blocked. Bool masks mark the positions a step cannot see.
        mask = torch.ones(size, size, dtype=torch.bool, device=tokens.device).triu(diagonal=1)
        normed = self.norm1(tokens)
        attended, _ = self.attn(normed, normed, normed, attn_mask=mask, need_weights=False)
        tokens = tokens + attended
        return tokens + self.mlp(self.norm2(tokens))

    def step(self, token, kv_cache=None):
        """Advance one causal codebook step using cached keys/values; matches forward()."""
        if token.ndim != 3 or token.shape[1] != 1:
            raise ValueError("DepthBlock.step expects token of shape [batch, 1, dim]")
        batch, _, dim = token.shape
        heads = self.attn.num_heads
        head_dim = dim // heads
        normed = self.norm1(token)
        qkv = F.linear(normed, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, 1, heads, head_dim).transpose(1, 2)
        k = k.view(batch, 1, heads, head_dim).transpose(1, 2)
        v = v.view(batch, 1, heads, head_dim).transpose(1, 2)
        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attended = attended.transpose(1, 2).contiguous().view(batch, 1, dim)
        attended = F.linear(attended, self.attn.out_proj.weight, self.attn.out_proj.bias)
        token = token + attended
        return token + self.mlp(self.norm2(token)), (k, v)


class DepthTransformer(nn.Module):
    """Eight teacher-forced Mimi codebooks on one backbone state. Not the frozen Moshi stack."""

    def __init__(self, hidden, dim, layers, heads, audio_vocab=AUDIO_VOCAB, codebooks=CODEBOOKS):
        super().__init__()
        if codebooks != CODEBOOKS or audio_vocab != AUDIO_VOCAB:
            raise ValueError("depth transformer is 8 codebooks of 2048")
        if dim % heads:
            raise ValueError("depth dim must divide evenly across heads")
        self.audio_vocab = audio_vocab
        self.in_proj = nn.Linear(hidden, dim)
        self.embed = nn.Embedding(audio_vocab, dim)
        self.blocks = nn.ModuleList(DepthBlock(dim, heads) for _ in range(layers))
        self.heads = nn.ModuleList(nn.Linear(dim, audio_vocab) for _ in range(codebooks))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, hidden, codes):
        batch, rows, _ = hidden.shape
        step0 = self.in_proj(hidden).flatten(0, 1).unsqueeze(1)
        earlier = self.embed(codes[:, :, :-1]).flatten(0, 1)
        tokens = torch.cat((step0, earlier), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        logits = torch.stack([head(tokens[:, index]) for index, head in enumerate(self.heads)], dim=1)
        return logits.reshape(batch, rows, CODEBOOKS, self.audio_vocab)

    @staticmethod
    def _sample_logits(logits, temperature=0.0, top_k=0, generator=None):
        if temperature < 0 or top_k < 0:
            raise ValueError("temperature and top_k must be nonnegative")
        if temperature == 0.0:
            return logits.argmax(dim=-1)
        scaled = logits.float() / temperature
        if 0 < top_k < scaled.shape[-1]:
            threshold = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, 1, generator=generator).squeeze(-1)

    def decode_step(self, hidden_row, temperature=0.0, top_k=0, generator=None, force_codes=None):
        """Autoregressively decode all 8 Mimi codebooks for one 80 ms state [batch, hidden] with KV caching."""
        if hidden_row.ndim != 2:
            raise ValueError("decode_step expects hidden_row of shape [batch, hidden]")
        if force_codes is not None:
            if tuple(force_codes.shape) != (hidden_row.shape[0], CODEBOOKS) or force_codes.dtype != torch.long:
                raise ValueError("force_codes must be int64 with shape [batch, 8]")
            if int(force_codes.min()) < 0 or int(force_codes.max()) >= self.audio_vocab:
                raise ValueError("force_codes must be in [0, 2048)")
        token = self.in_proj(hidden_row).unsqueeze(1)
        caches = [None] * len(self.blocks)
        chosen = []
        logits = []
        for index, head in enumerate(self.heads):
            x = token
            for layer_index, block in enumerate(self.blocks):
                x, caches[layer_index] = block.step(x, caches[layer_index])
            step_logits = head(x[:, 0])
            logits.append(step_logits)
            if force_codes is not None:
                code = force_codes[:, index]
            else:
                code = self._sample_logits(step_logits, temperature=temperature, top_k=top_k, generator=generator)
            chosen.append(code)
            if index + 1 < CODEBOOKS:
                token = self.embed(code).unsqueeze(1)
        return torch.stack(chosen, dim=1), torch.stack(logits, dim=1)


class NativeDuplex(nn.Module):
    """Projector, yield head, and depth transformer on one frozen backbone step."""

    def __init__(self, hidden, encoder_dim, depth_dim, depth_layers, depth_heads,
                 yield_inner, yield_layers, yield_window):
        super().__init__()
        self.projector = AudioProjector(hidden, encoder_dim)
        self.blank = nn.Parameter(torch.zeros(hidden))
        self.blank_head = nn.Linear(hidden, 1)
        self.yield_head = CausalYieldHead(hidden, encoder_dim, yield_inner, yield_layers, yield_window)
        self.depth = DepthTransformer(hidden, depth_dim, depth_layers, depth_heads)
        # Previous-row assistant codes. Zero so the frozen text step is unchanged at step 0.
        self.code_up = nn.Linear(depth_dim, hidden, bias=False)
        nn.init.zeros_(self.code_up.weight)
        self.hidden = hidden

    def forward(self, backbone, stub, user_frames, codes, text, assistant):
        if assistant not in (0, 1):
            raise ValueError("assistant channel must be 0 or 1")
        assistant_codes = codes[:, :, assistant]
        frames = user_frames[:, :, 1 - assistant]
        delayed_text = DuplexHeads.previous(text, text.new_full((), -1))
        text_embed = stub.embed(delayed_text.clamp_min(0))
        rows = torch.where(delayed_text[..., None] < 0, self.blank, text_embed)
        delayed_codes = DuplexHeads.previous(assistant_codes, torch.zeros_like(assistant_codes[:, :1]))
        summary = self.depth.embed(delayed_codes).sum(dim=2)
        rows = rows + self.projector(frames) + self.code_up(summary)
        hidden = backbone(rows, token_ids=delayed_text)
        text_logits = torch.cat((stub.forward_lm(hidden), self.blank_head(hidden)), dim=-1)
        return text_logits, self.depth(hidden, assistant_codes), self.yield_head(frames, hidden)

    def init_stream(self, batch_size=1, device=None, dtype=None):
        """Initialize causal streaming state for row-by-row 80 ms inference."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        ref = self.blank
        device = ref.device if device is None else device
        dtype = ref.dtype if dtype is None else dtype
        return {
            "row": 0,
            "prev_text": torch.full((batch_size,), -1, dtype=torch.long, device=device),
            "prev_codes": torch.zeros(batch_size, CODEBOOKS, dtype=torch.long, device=device),
            "yield_state": self.yield_head.init_state(batch_size, device=device, dtype=dtype),
        }

    def step_row(
        self,
        backbone_step,
        stub,
        user_frame,
        state,
        *,
        text_temperature=0.0,
        text_top_k=0,
        audio_temperature=0.0,
        audio_top_k=0,
        generator=None,
        force_text=None,
        force_codes=None,
    ):
        """Run one causal 80 ms duplex row autoregressively from user_frame [batch, encoder_dim]."""
        encoder_dim = self.projector.norm.normalized_shape[0]
        if user_frame.ndim != 2 or user_frame.shape[1] != encoder_dim:
            raise ValueError(f"user_frame must have shape [batch, {encoder_dim}]")
        batch = user_frame.shape[0]
        prev_text = state["prev_text"]
        prev_codes = state["prev_codes"]
        if prev_text.shape != (batch,) or prev_codes.shape != (batch, CODEBOOKS):
            raise ValueError("stream state batch size does not match user_frame")
        text_embed = stub.embed(prev_text.clamp_min(0))
        row_in = torch.where(prev_text.unsqueeze(-1) < 0, self.blank, text_embed)
        summary = self.depth.embed(prev_codes).sum(dim=1)
        row_in = row_in + self.projector(user_frame) + self.code_up(summary)
        hidden = backbone_step(row_in.unsqueeze(1), token_ids=prev_text.unsqueeze(1))
        if hidden.ndim != 3 or hidden.shape[:2] != (batch, 1) or hidden.shape[2] != self.hidden:
            raise ValueError("backbone_step must return [batch, 1, hidden]")
        hidden_row = hidden[:, 0]
        lm_logits = stub.forward_lm(hidden_row)
        vocab = lm_logits.shape[-1]
        text_logits = torch.cat((lm_logits, self.blank_head(hidden_row)), dim=-1)
        if force_text is not None:
            if force_text.shape != (batch,) or force_text.dtype != torch.long:
                raise ValueError("force_text must be int64 with shape [batch]")
            if int(force_text.min()) < -1 or int(force_text.max()) >= vocab:
                raise ValueError("force_text must be in [-1, vocab)")
            next_text = force_text
        else:
            raw_text = DepthTransformer._sample_logits(
                text_logits, temperature=text_temperature, top_k=text_top_k, generator=generator
            )
            next_text = torch.where(raw_text == vocab, torch.full_like(raw_text, -1), raw_text)
        audio_codes, audio_logits = self.depth.decode_step(
            hidden_row,
            temperature=audio_temperature,
            top_k=audio_top_k,
            generator=generator,
            force_codes=force_codes,
        )
        yield_logit = self.yield_head.step(user_frame, hidden_row, state["yield_state"])
        eot_prob = (1.0 - F.softmax(text_logits.float(), dim=-1)[:, -1]).clamp(0.0, 1.0)
        row_index = int(state["row"])
        state["prev_text"] = next_text.detach()
        state["prev_codes"] = audio_codes.detach()
        state["row"] = row_index + 1
        return {
            "row": row_index,
            "text_token": next_text,
            "text_logits": text_logits,
            "eot_prob": eot_prob,
            "audio_codes": audio_codes,
            "audio_logits": audio_logits,
            "yield_logit": yield_logit,
            "yield_prob": torch.sigmoid(yield_logit.float()),
        }


class FrozenStub(nn.Module):
    """One frozen map of the right width. Does not load Inkling or Qwen 4 weights."""

    def __init__(self, hidden, vocab, identity_text=False):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.step = nn.Linear(hidden, hidden, bias=False)
        self.lm = nn.Linear(hidden, vocab, bias=False)
        self.vocab = vocab
        if identity_text:
            eye = min(vocab, hidden)
            with torch.no_grad():
                self.embed.weight.zero_()
                self.step.weight.copy_(torch.eye(hidden))
                self.lm.weight.zero_()
                self.embed.weight[:eye, :eye].copy_(torch.eye(eye))
                self.lm.weight[:eye, :eye].copy_(torch.eye(eye))
        self.requires_grad_(False)

    def forward_lm(self, hidden):
        return self.lm(hidden)

    def forward(self, inputs, token_ids=None):
        return self.step(inputs)


class LoRADelta(nn.Module):
    """Low-rank update. B starts at zero, so the frozen map is unchanged until it trains."""

    def __init__(self, hidden, rank):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.rank = rank
        self.alpha = 2 * rank
        self.A = nn.Parameter(torch.empty(rank, hidden))
        self.B = nn.Parameter(torch.zeros(hidden, rank))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def delta(self, inputs):
        scale = self.alpha / self.rank
        return inputs.matmul(self.A.t()).matmul(self.B.t()).mul(scale)


def joint_loss(text_logits, audio_logits, text, codes, vocab, *, blank_weight=1.0, semantic_weight=1.0):
    if blank_weight < 0:
        raise ValueError("blank_weight must be nonnegative")
    if semantic_weight <= 0:
        raise ValueError("semantic_weight must be positive")
    text_targets = text.masked_fill(text < 0, vocab)
    if blank_weight == 1.0:
        text_loss = F.cross_entropy(text_logits.flatten(0, 1).float(), text_targets.flatten())
    else:
        flat_targets = text_targets.flatten()
        per_text = F.cross_entropy(text_logits.flatten(0, 1).float(), flat_targets, reduction="none")
        weights = torch.where(
            flat_targets == vocab,
            torch.full_like(per_text, float(blank_weight)),
            torch.ones_like(per_text),
        )
        denom = weights.sum()
        text_loss = (per_text * weights).sum() / denom if float(denom.item()) > 0.0 else per_text.sum() * 0.0
    if semantic_weight == 1.0:
        audio_loss = F.cross_entropy(audio_logits.flatten(0, 2).float(), codes.flatten())
    else:
        per_audio = F.cross_entropy(
            audio_logits.flatten(0, 2).float(), codes.flatten(), reduction="none"
        ).reshape(codes.shape)
        cb_weights = torch.ones(codes.shape[-1], device=per_audio.device, dtype=per_audio.dtype)
        cb_weights[0] = float(semantic_weight)
        cb_weights = cb_weights / cb_weights.mean()
        audio_loss = (per_audio * cb_weights).mean()
    return text_loss, audio_loss


_DUPLICATE_TARGET = object()


def load_targets_index(targets):
    """Parse a text_targets.py JSONL file once into a {(conv, first_frame): record} lookup."""
    index = {}
    with targets.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["conv"], row["first_frame"])
            index[key] = _DUPLICATE_TARGET if key in index else row
    return index


def load_emilia_shard(path, targets, assistant, encoder_dim, device, *, targets_index=None,
                      with_activity=False, with_conversation=False):
    """Load one two-channel shard, optionally returning (conversation ID, tensors)."""
    if assistant not in (0, 1):
        raise ValueError("assistant channel must be 0 or 1")
    packed = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(packed, dict):
        raise ValueError("shard must be a dict")
    for key in packed:
        lowered = str(key).lower().replace("-", "_")
        if any(bad in lowered for bad in ("bridge", "dots", "talker", "qwen3_tts", "fusion")):
            raise ValueError(f"refusing shard field {key}")
    codes = packed["codes"]
    frames = packed["frames"]
    if codes.ndim != 3 or codes.shape[1:] != (2, CODEBOOKS) or codes.dtype != torch.long or not codes.numel():
        raise ValueError("codes must be a nonempty int64 tensor of shape [rows, 2, 8]")
    if int(codes.min()) < 0 or int(codes.max()) >= AUDIO_VOCAB:
        raise ValueError("codec IDs must be in [0, 2048)")
    if frames.shape != (codes.shape[0], 2, encoder_dim) or not frames.dtype.is_floating_point:
        raise ValueError(f"frames must be float [rows, 2, {encoder_dim}] from the frozen encoder")
    if "samples" in packed and tuple(packed["samples"].shape) != (codes.shape[0], 2, FRAME_SAMPLES):
        raise ValueError("raw audio, when present, must be 1280 samples per row at 16 kHz")
    if targets_index is not None:
        record = targets_index.get((packed["conv"], packed["first_frame"]))
        records = [] if record is None or record is _DUPLICATE_TARGET else [record]
    else:
        with targets.open(encoding="utf-8") as handle:
            records = [row for line in handle if line.strip() and (row := json.loads(line))["conv"] == packed["conv"]
                       and row["first_frame"] == packed["first_frame"]]
    if len(records) != 1 or records[0]["frames"] != codes.shape[0] or records[0]["frame_hz"] != ROW_HZ:
        raise ValueError("expected one matching 12.5 Hz text target shard")
    side = "ab"[assistant]
    labels = records[0]["text_targets"][side]
    if len(labels) != codes.shape[0]:
        raise ValueError("text targets and codec rows have different lengths")
    text = torch.tensor([-1 if token is None else token for token in labels], dtype=torch.long)
    yield_labels = packed.get("yield")
    if yield_labels is not None and packed.get("assistant", side) != side:
        raise ValueError(f"{path}: yield labels are for a different speaker. Re-encode with --assistant {side}")
    if yield_labels is not None and tuple(yield_labels.shape) != (codes.shape[0],):
        raise ValueError("yield labels must be one value per row")
    frames = frames.unsqueeze(0).to(device=device, dtype=torch.float32)
    codes = codes.unsqueeze(0).to(device)
    text = text.unsqueeze(0).to(device)
    if yield_labels is not None:
        yield_labels = yield_labels.to(device=device, dtype=torch.float32).unsqueeze(0)
    shard = frames, codes, text, yield_labels
    if with_activity:
        # Native shards store normalized 16 kHz audio. Keep only the CPU mask for validation.
        samples = packed.get("samples")
        active = None
        if samples is not None and samples.is_floating_point():
            pcm = samples[:, assistant].float()
            if torch.isfinite(pcm).all() and pcm.abs().max() <= 1:
                active = (pcm.square().mean(-1) > 10 ** (-45 / 10)).unsqueeze(0)
        shard = (*shard, active)
    return (packed["conv"], shard) if with_conversation else shard


def split_adapter_state(module):
    state = {name: value.detach().cpu() for name, value in module.state_dict().items()}
    projector = {name.split(".", 1)[1]: value for name, value in state.items() if name.startswith("projector.")}
    heads = {name: value for name, value in state.items() if not name.startswith("projector.")}
    if not projector or not heads or any(name.startswith("projector.") for name in heads):
        raise RuntimeError("adapter state did not split into projector and heads")
    return projector, heads


def save_adapters(directory, module, lora, meta):
    """Write lora.pt, audio_proj.pt, and heads.pt. Nothing else."""
    directory.mkdir(parents=True, exist_ok=True)
    projector, heads = split_adapter_state(module)
    payloads = {
        "audio_proj.pt": {"weights": projector, **meta},
        "heads.pt": {"weights": heads, **meta},
        "lora.pt": {
            "weights": {} if lora is None else {"A": lora.A.detach().cpu(), "B": lora.B.detach().cpu()},
            "rank": 0 if lora is None else lora.rank,
            "alpha": 0 if lora is None else lora.alpha,
            "merge": "W += (alpha / rank) * B @ A",
            **meta,
        },
    }
    if set(payloads) != set(ADAPTER_FILES):
        raise RuntimeError("trainer must write only lora.pt, audio_proj.pt, and heads.pt")
    for name, payload in payloads.items():
        blob = json.dumps({key: value for key, value in payload.items() if key != "weights"})
        if any(bad in blob.lower() for bad in ("bridge.pt", "dots.tts", "qwen3-tts", "userchannelfusion")):
            raise RuntimeError(f"{name} metadata names a rejected module")
        temporary = directory / f".{name}.tmp"
        torch.save(payload, temporary)
        temporary.replace(directory / name)
    return {name: (directory / name).stat().st_size for name in ADAPTER_FILES}
