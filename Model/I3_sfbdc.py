"""S-FBDC-v2: explicit probability/distance/soft-boundary risk modeling."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class SFBDCLogitsAdapter(nn.Module):
    def __init__(self, classes:int=4, mask_dim:int=4):
        super().__init__(); h=max(8,classes*2)
        self.film=nn.Linear(mask_dim,2*classes)
        self.remote=nn.Sequential(nn.Conv3d(classes+2,h,1),nn.GELU(),nn.Conv3d(h,classes,3,padding=1))
        self.boundary=nn.Sequential(nn.Conv3d(classes+2,h,1),nn.GELU(),nn.Conv3d(h,classes,3,padding=1))
        self.proj=nn.Conv3d(classes,classes,1); nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.last_stats={}
    def forward(self,logits,mask):
        if mask.ndim==1: mask=mask[None].expand(logits.shape[0],-1)
        p=torch.softmax(logits.float(),1); fg=p[:,1:].sum(1,keepdim=True)
        # Entropy is computed from predicted probabilities, not decoder features.
        entropy=-(p*p.clamp_min(1e-8).log()).sum(1,keepdim=True); entropy=entropy/(torch.log(torch.tensor(float(logits.shape[1]),device=logits.device)))
        occupancy=F.avg_pool3d(fg,9,1,4)
        gx=fg[:,:,1:]-fg[:,:,:-1]; gy=fg[:,:,:,1:]-fg[:,:,:,:-1]; gz=fg[:,:,:,:,1:]-fg[:,:,:,:,:-1]
        edge=torch.zeros_like(fg); edge[:,:,1:]+=gx.abs(); edge[:,:,:,1:]+=gy.abs(); edge[:,:,:,:,1:]+=gz.abs(); edge=edge/3
        # Conservative probability-derived risk maps. Large max-pool support
        # protects small low-confidence lesions from remote suppression.
        near=F.avg_pool3d(fg,7,1,3)
        subject_support=F.max_pool3d(fg,31,1,15)
        far_from_subject=(1.0-subject_support).clamp(0,1)
        remote_risk=torch.sigmoid((entropy-0.55)*10.0)*torch.sigmoid((0.30-near)*12.0)*far_from_subject
        # Restrict detail correction to a narrow soft-boundary band.
        boundary_band=torch.sigmoid((edge-0.08)*24.0)
        boundary_risk=torch.sigmoid((entropy-0.35)*8.0)*boundary_band
        ga,be=self.film(mask).chunk(2,1); sh=(logits.shape[0],logits.shape[1],1,1,1); conditioned=logits*(1+ga.view(sh))+be.view(sh)
        rr=self.remote(torch.cat([conditioned,remote_risk,near],1)); rb=self.boundary(torch.cat([logits,boundary_risk,near],1))
        # Conservative residual amplitude limits displacement of Full predictions.
        residual=0.25*self.proj(torch.tanh(rr*remote_risk+rb*boundary_risk))
        self.last_stats={'entropy_mean':float(entropy.detach().mean()),'remote_risk_mean':float(remote_risk.detach().mean()),'boundary_risk_mean':float(boundary_risk.detach().mean()),'remote_p95':float(torch.quantile(remote_risk.detach().flatten(),.95)),'boundary_p95':float(torch.quantile(boundary_risk.detach().flatten(),.95))}
        return logits+residual
