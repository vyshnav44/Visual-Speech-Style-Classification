"""Stage 8C device-capable derivative of preserved Stage 8B model; same architecture."""
import math
import torch
from torch import nn


def positions(length, width, dtype, device):
    t = torch.arange(length, dtype=torch.float32, device=device)[:, None]
    scale = torch.exp(torch.arange(0, width, 2, device=device) * (-math.log(10000.) / width))
    result = torch.zeros(length, width, device=device)
    result[:, 0::2] = torch.sin(t * scale)
    result[:, 1::2] = torch.cos(t * scale)
    return result.to(dtype)


def masked_mean(x, mask):
    return x.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(1).clamp_min(1)[:, None]


class HierarchicalTemporalTransformer(nn.Module):
    """[B,W,25,9] float32 values + bool validity/support -> [B] logits, abstain.

    Forward canonicalizes unavailable values, including NaN placeholders. Missing
    observed frames retain position and masks; padding never contributes attention
    keys or pooling. All-missing windows bypass attention. Recording positions use
    compact valid-window order, making inserted padding inert. Caller must supply
    chronological windows; metadata, absolute times and duration are never inputs.
    Abstention logits are zero placeholders and must not become predictions/loss.
    """
    def __init__(self, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(19, 64)
        def encoder(layers):
            layer = nn.TransformerEncoderLayer(64, 4, 128, dropout, activation='gelu',
                                              batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(64),
                                         enable_nested_tensor=False)
        self.frames = encoder(2)
        self.recordings = encoder(1)
        # TransformerEncoder clones initial layer weights; reset independently.
        for layer in list(self.frames.layers) + list(self.recordings.layers):
            for parameter in layer.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(64, 1)

    def forward(self, values, validity, support):
        device = values.device
        if any(t.device != device for t in (validity, support)) or any(p.device != device for p in self.parameters()):
            raise ValueError('Inputs and model must share one device')
        if values.ndim != 4 or values.shape[2:] != (25, 9):
            raise ValueError('Expected values [B,W,25,9]')
        b, w = values.shape[:2]
        if b == 0 or w == 0 or validity.shape != values.shape or support.shape != values.shape[:-1]:
            raise ValueError('Invalid batch/window/mask dimensions')
        if values.dtype != torch.float32 or validity.dtype != torch.bool or support.dtype != torch.bool:
            raise ValueError('Expected float32 values and Boolean masks')
        if (validity & ~support[..., None]).any():
            raise ValueError('Valid measurements outside support')
        if not torch.isfinite(values[validity]).all():
            raise ValueError('Nonfinite valid measurements')
        # Interior absent support is not a missing measurement: preserve that row
        # with support=True and validity=False. Only suffix support padding allowed.
        if ((~support[..., :-1]) & support[..., 1:]).any():
            raise ValueError('Frame support must be a prefix')
        clean = values.masked_fill(~validity, 0)
        x = torch.cat((clean, validity.float(), support[..., None].float()), -1)
        x = x.reshape(b*w, 25, 19)
        frame_support = support.reshape(b*w, 25)
        usable = validity.any((-1, -2)).reshape(b*w)
        embeddings = values.new_zeros((b*w, 64))
        if usable.any():
            selected_support = frame_support[usable]
            encoded = self.projection(x[usable]) + positions(25, 64, values.dtype, device)
            encoded = self.frames(encoded, src_key_padding_mask=~selected_support)
            embeddings[usable] = masked_mean(encoded, selected_support).to(embeddings.dtype)
        embeddings = embeddings.reshape(b, w, 64)
        window_support = usable.reshape(b, w)
        abstain = ~window_support.any(1)
        # Differentiable zero also permits a synthetic all-abstain backward test.
        logits = self.head.weight.sum().expand(b) * 0
        if (~abstain).any():
            mask = window_support[~abstain]
            order = (mask.long().cumsum(1) - 1).clamp_min(0)
            encoded = embeddings[~abstain] + positions(w, 64, values.dtype, device)[order]
            encoded = self.recordings(encoded, src_key_padding_mask=~mask)
            pooled = masked_mean(encoded, mask)
            logits = logits.clone()
            logits[~abstain] = self.head(self.dropout(pooled)).squeeze(-1).to(logits.dtype)
        return logits, abstain
