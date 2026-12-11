# SPDX-License-Identifier: MIT
"""Causal text and audio training heads for a text backbone."""

import torch
from torch import nn
from torch.nn import functional as F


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
        self.text_vocab = token_embedding.num_embeddings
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

        hidden = backbone(rows)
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
