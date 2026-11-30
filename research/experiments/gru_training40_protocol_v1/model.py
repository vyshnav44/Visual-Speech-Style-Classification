"""Small CPU GRU. Metadata/targets never enter its forward signature."""
import torch
from torch import nn

class GRUClassifier(nn.Module):
    def __init__(self,representation='primary'):
        super().__init__()
        if representation not in ('primary','values_only','missingness_only'):raise ValueError('Unknown neural representation')
        self.representation=representation
        self.gru=nn.GRU(9 if representation=='values_only' else 19,32,num_layers=1,batch_first=True,bidirectional=False,dropout=0)
        self.dropout=nn.Dropout(0.1);self.head=nn.Linear(32,1)

    def forward(self,values,feature_mask,support_mask):
        if values.ndim!=3 or values.shape[1:]!=(25,9) or feature_mask.shape!=values.shape or support_mask.shape!=values.shape[:2]:raise ValueError('Expected canonical batched shapes')
        if values.dtype!=torch.float32 or feature_mask.dtype!=torch.bool or support_mask.dtype!=torch.bool:raise ValueError('Input dtype')
        if any(t.device.type!='cpu' for t in (values,feature_mask,support_mask)):raise ValueError('CPU-only experiment')
        if not torch.isfinite(values).all() or (feature_mask&~support_mask.unsqueeze(-1)).any() or (values[~feature_mask]!=0).any():raise ValueError('Finite/mask/zero contract')
        lengths=support_mask.sum(dim=1)
        if (lengths==0).any() or not torch.equal(support_mask,torch.arange(25)[None,:]<lengths[:,None]):raise ValueError('Invalid support prefix')
        abstain=~feature_mask.any(dim=(1,2));active=~abstain
        # Zero logits for abstentions are placeholders, NEVER class predictions.
        logits=values.new_zeros(values.shape[0])
        if active.any():
            v=values[active]
            if self.representation=='missingness_only':v=torch.zeros_like(v)
            x=v if self.representation=='values_only' else torch.cat((v,feature_mask[active].float(),support_mask[active].unsqueeze(-1).float()),dim=-1)
            output,_=self.gru(x)
            hidden=output[torch.arange(len(output)),lengths[active]-1]
            logits[active]=self.head(self.dropout(hidden)).squeeze(-1)
        return logits,abstain
