"""Original temporal architecture with an optional appended motion projection.

The original 19 channels are an exact prefix. Shared parameters are initialized
identically, and added projection columns start at zero, so initial functions
match. This adds parameters without changing attention depth or sequence length.
"""
import importlib.util
import torch
from torch import nn
from ccv2.contracts import CHANNELS

from ccv2.models import historical as original

class MotionTransformer(original.HierarchicalTemporalTransformer):
    def __init__(self,enhanced=False):
        super().__init__()
        self.enhanced=enhanced;self.channels=len(CHANNELS) if enhanced else 19
        if enhanced:
            rng=torch.get_rng_state()
            old=self.projection
            self.projection=nn.Linear(self.channels,64)
            with torch.no_grad():
                self.projection.weight.zero_();self.projection.weight[:,:19].copy_(old.weight)
                self.projection.bias.copy_(old.bias)
            torch.set_rng_state(rng)

    def forward(self,packed):
        if packed.dtype!=torch.float32 or packed.ndim!=4 or packed.shape[1:]!=(4,25,self.channels):
            raise ValueError(f'Expected float32 [B,4,25,{self.channels}]')
        if not torch.isfinite(packed).all():raise ValueError('Nonfinite model input')
        mask_fields=torch.cat((packed[...,9:19],packed[...,35:]),-1) if self.enhanced else packed[...,9:19]
        if not ((mask_fields==0)|(mask_fields==1)).all():raise ValueError('Nonbinary masks/support')
        validity=packed[...,9:18].bool();support=packed[...,18].bool()
        if (validity & ~support[...,None]).any():raise ValueError('Valid measurement outside support')
        if ((~support[...,:-1]) & support[...,1:]).any():raise ValueError('Support must be a prefix')
        clean=packed.clone();clean[...,:9]=clean[...,:9].masked_fill(~validity,0)
        if self.enhanced:
            extra_mask=packed[...,35:].bool()
            if (extra_mask & ~support[...,None]).any():raise ValueError('Motion outside support')
            clean[...,19:35]=clean[...,19:35].masked_fill(~extra_mask,0)
        b,w=packed.shape[:2];x=clean.reshape(b*w,25,self.channels)
        frame_support=support.reshape(b*w,25)
        usable=validity.any((-1,-2)).reshape(b*w)
        embeddings=packed.new_zeros((b*w,64))
        if usable.any():
            ss=frame_support[usable]
            encoded=self.projection(x[usable])+original.positions(25,64,packed.dtype,packed.device)
            encoded=self.frames(encoded,src_key_padding_mask=~ss)
            embeddings[usable]=original.masked_mean(encoded,ss).to(embeddings.dtype)
        embeddings=embeddings.reshape(b,w,64);window_support=usable.reshape(b,w)
        abstain=~window_support.any(1)
        logits=self.head.weight.sum().expand(b)*0
        if (~abstain).any():
            mask=window_support[~abstain];order=(mask.long().cumsum(1)-1).clamp_min(0)
            encoded=embeddings[~abstain]+original.positions(w,64,packed.dtype,packed.device)[order]
            encoded=self.recordings(encoded,src_key_padding_mask=~mask)
            pooled=original.masked_mean(encoded,mask);logits=logits.clone()
            logits[~abstain]=self.head(self.dropout(pooled)).squeeze(-1).to(logits.dtype)
        return logits,abstain

def make_model(seed,enhanced=False):
    torch.manual_seed(seed)
    return MotionTransformer(enhanced)
