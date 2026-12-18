# SPDX-License-Identifier: MIT
"""Train a speech-only residual on the reply prefixes the listener actually induces.

Use train_duplex.FrozenHFBackbone in eval mode and train-only semantic questions.
Feed the matching transcript to the frozen teacher, never to the student. Do not
apply this objective to turn taking or other cues absent from the transcript.
Keep both factors in FP32 on the same device as the listener rows. For example,
with an optimizer over correction.parameters() only, one step is

    optimizer.zero_grad(set_to_none=True)
    rows = correction(raw_speech, out_norm)
    loss, choices = speech_reply_kl(backbone, rows, transcript_ids)
    loss.backward()
    optimizer.step()
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


# Same prompt, assistant switch and stop IDs as codec/v7-iq-stream.ts.
OPENING = (200002, 200004, 4836, 149878, 150921, 11, 150934, 178490, 150893,
           149881, 150011, 156021, 13, 200010, 200002, 200004, 34182, 279,
           154554, 150628, 25, 220, 15, 200010, 200000, 200004)
SWITCH = (200010, 200001, 200004)
STOPS = (200010, 200006)


class SpeechCorrection(nn.Module):
    """Add B(Ah) to raw V7.1 speech rows before Inkling's embedding norm.

    h is the final out_norm output (endpoint columns 2480:3504). Both inputs
    are frozen. Text-only calls use the original model and never enter here.
    """

    def __init__(self, rank, *, width=1024, hidden=2304):
        super().__init__()
        if type(rank) is not int or not 1 <= rank <= min(width, hidden):
            raise ValueError("invalid speech correction rank")
        self.A = nn.Parameter(torch.empty(rank, width, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(hidden, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, rows, h, *, enabled=True):
        if not enabled:
            return rows
        if (rows.ndim != 2 or rows.shape[1] != self.B.size(0)
                or h.shape != (rows.size(0), self.A.size(1))):
            raise ValueError("expected aligned speech and out_norm rows")
        with torch.autocast(self.A.device.type, enabled=False):
            delta = F.linear(F.linear(h.detach().float(), self.A), self.B)
            return rows.detach().float() + delta

    @torch.no_grad()
    def merged_weight(self, weight):
        """Replace only prosody_head.weight in a copy of the listener state.

        Small updates can disappear on cast. Check the saved weight and its
        effect on independent speech rows before accepting any trained model.
        """
        if weight.shape != (self.B.size(0), self.A.size(1)) or not weight.is_floating_point():
            raise ValueError("expected the original listener projection")
        with torch.autocast(self.A.device.type, enabled=False):
            merged = (weight.float() + self.B @ self.A).to(weight.dtype)
        if not torch.isfinite(merged).all():
            raise FloatingPointError("invalid merged listener weights")
        return merged


def speech_reply_kl(backbone, rows, written_ids, *, decisions=4, opening=OPENING,
                    switch=SWITCH, stops=STOPS):
    """Return mean KL(speech || written) in nats and the greedy speech IDs.

    One unpadded question per call. Roll out again after each update. The
    teacher and student see identical prior speech IDs, including on the
    final prediction. A predicted stop contributes to the loss but is never
    appended. No generation graph, shared KV state or teacher gradients.
    """
    if (backbone.model_type != "inkling2_loop_text" or backbone.model.training
            or any(p.requires_grad for p in backbone.model.parameters())):
        raise ValueError("expected frozen Inkling in evaluation mode")
    if type(decisions) is not int or not 1 <= decisions <= 4:
        raise ValueError("expected one to four decisions")
    if (rows.ndim != 2 or not rows.size(0) or rows.size(1) != backbone.hidden
            or not rows.is_floating_point() or not torch.isfinite(rows).all()):
        raise ValueError("expected finite pre-normalization speech rows")
    for ids in (opening, written_ids, switch, stops):
        if not ids or any(type(i) is not int or not 0 <= i < backbone.vocab for i in ids):
            raise ValueError("expected nonempty sequences of valid token IDs")

    def embed(ids):
        return backbone.embed(torch.tensor([ids], device=rows.device))[0]

    def predict(prefix, prior):
        x = torch.cat((prefix, embed(prior))) if prior else prefix
        hidden = backbone(x[None])
        return backbone.forward_lm(hidden[:, -len(prior) - 1:])[0].float()

    start, reply = embed(opening), embed(switch)
    speech = torch.cat((start, rows, reply))
    with torch.no_grad():
        choices = []
        for _ in range(decisions):
            scores = predict(speech, choices)[-1]
            if not torch.isfinite(scores).all():
                raise FloatingPointError("invalid rollout logits")
            token = int(scores.argmax())
            choices.append(token)
            if token in stops:
                break
        prior = choices[:-1]
        text = torch.cat((start, embed(written_ids), reply))
        teacher = predict(text, prior).log_softmax(-1)

    student = predict(speech, prior)
    if student.argmax(-1).tolist() != choices:
        raise RuntimeError("speech decisions changed during gradient replay")
    loss = F.kl_div(teacher, student.log_softmax(-1), log_target=True, reduction="batchmean")
    if not torch.isfinite(loss):
        raise FloatingPointError("invalid speech KL")
    return loss, choices
