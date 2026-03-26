from nflows.flows import Flow
from nflows.distributions.normal import StandardNormal
from nflows.transforms.base import CompositeTransform
from nflows.transforms.normalization import ActNorm
from nflows.transforms.coupling import AffineCouplingTransform
from nflows.transforms.permutations import ReversePermutation
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np



class CondNet(nn.Module):
    def __init__(self, in_features, out_features, cond_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features + cond_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, out_features),
        )

    def forward(self, x, context):
        # context: [B, cond_dim], x: [B, in_features]
        x_cat = torch.cat([x, context], dim=-1)
        return self.net(x_cat)


class ConditionalFlow(nn.Module):
    def __init__(self, img_dim=96*96*3, cond_dim=128, n_layers=4):
        super().__init__()
        self.img_dim  = img_dim
        self.cond_dim = cond_dim

        # Flatten image → 1D, then project down to a tractable dim
        self.img_proj   = nn.Linear(img_dim, 512)
        self.img_unproj = nn.Linear(512, img_dim)
        flow_dim = 512

        transforms_list = []
        for _ in range(n_layers):
            transforms_list += [
                ActNorm(flow_dim),
                ReversePermutation(features=flow_dim),
                AffineCouplingTransform(
                    mask=torch.arange(flow_dim) % 2, 
                    transform_net_create_fn=lambda in_f, out_f: CondNet(in_f, out_f, cond_dim), # the network that estimates affine transformation parameters
                ),
            ]

        self.flow = Flow(
            transform=CompositeTransform(transforms_list),
            distribution=StandardNormal([flow_dim]),
        )


    def log_prob(self, images, context):
        """images: [B, C, H, W], context: [B, cond_dim]"""
        x = images.view(images.size(0), -1) 
        x = self.img_proj(x)
        return self.flow.log_prob(x, context=context)

    @torch.no_grad()
    def sample(self, n, context):
        h = w = int((self.img_dim // 3) ** 0.5)
        x = self.flow.sample(n, context=context)
        x = self.img_unproj(x)
        return x.view(n, 3, h, w).clamp(0, 1)