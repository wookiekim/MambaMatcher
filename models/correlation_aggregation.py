import functools

import torch.nn.functional as F
import torch
from torch import nn, einsum
import numpy as np
from einops import rearrange, repeat

import numpy as np

import torch
from torch import nn

from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange

from mamba_ssm import Mamba
from models.conv4d import Conv4d
from models.mamba_aggregator import Mamba1D_bidirectional, PlainMamba2D
from models.fastformer import Match2Match

from utils.zorder_curve import *

def get_4d_sinusoidal_positional_embedding(H, W, C):
    # Generate position indices
    h = np.arange(H)
    w = np.arange(W)
    hh, ww = np.meshgrid(h, w, indexing='ij')
    hh = hh[:, :, np.newaxis, np.newaxis]
    ww = ww[:, :, np.newaxis, np.newaxis]

    # Calculate positional embeddings
    dim_half = C // 2
    div_term = np.exp(np.arange(0, dim_half, 2) * -(np.log(10000.0) / dim_half))

    pe = np.zeros((H, W, H, W, C))

    pe[:, :, :, :, 0:dim_half:2] = np.sin(hh * div_term)
    pe[:, :, :, :, 1:dim_half:2] = np.cos(hh * div_term)
    pe[:, :, :, :, dim_half::2] = np.sin(ww * div_term)
    pe[:, :, :, :, dim_half+1::2] = np.cos(ww * div_term)

    return pe


class ReverseTensor(nn.Module):
    def __init__(self, dim):
        super(ReverseTensor, self).__init__()
        self.dim = dim

    def forward(self, x):
        # Index with None or : implies full slice. Negative step reverses the dimension.
        indices = [slice(None)] * len(x.shape)
        indices[self.dim] = torch.arange(x.size(self.dim) - 1, -1, -1)
        return x[tuple(indices)]


def l2normalize(x, dim):
    r"""L1-normalization"""
    return x / x.norm(p=2, dim=dim, keepdim=True)


def cosine_similarity_chunkwise(src_feats, trg_feats, featside, chunk_size=512):
    correlations = []

    # Split features into chunks
    chunked_src_feats = []
    chunked_trg_feats = []

    for src_feat, trg_feat in zip(src_feats, trg_feats):
        chunked_src_feat = torch.chunk(src_feat, src_feat.size()[1] // chunk_size, 1)
        chunked_trg_feat = torch.chunk(trg_feat, trg_feat.size()[1] // chunk_size, 1)

        chunked_src_feats.extend(list(chunked_src_feat))
        chunked_trg_feats.extend(list(chunked_trg_feat))

    # Then repeat computation
    for src_feat, trg_feat in zip(chunked_src_feats, chunked_trg_feats):
        
        src_feat = F.interpolate(
            src_feat, featside, mode="bilinear", align_corners=True
        )
        trg_feat = F.interpolate(
            trg_feat, featside, mode="bilinear", align_corners=True
        )

        src_feat = l2normalize(src_feat, dim=1)
        trg_feat = l2normalize(trg_feat, dim=1)

        bsz, nch, side, side = src_feat.size()
        src_feat = src_feat.view(bsz, nch, -1)
        trg_feat = trg_feat.view(bsz, nch, -1)
        corr = torch.einsum("b c x, b c y -> b x y", src_feat, trg_feat)
        correlations.append(corr.view(bsz, 1, side, side, side, side))

    return correlations


def interpolate4d(tensor4d, size):
    bsz, h1, w1, h2, w2 = tensor4d.size()
    tensor4d = tensor4d.view(bsz, h1, w1, -1).permute(0, 3, 1, 2)
    tensor4d = F.interpolate(tensor4d, size, mode="bilinear", align_corners=True)
    tensor4d = tensor4d.view(bsz, h2, w2, -1).permute(0, 3, 1, 2)
    tensor4d = F.interpolate(tensor4d, size, mode="bilinear", align_corners=True)
    tensor4d = tensor4d.view(bsz, size[0], size[0], size[0], size[0])
    return tensor4d


class FastFormer(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(FastFormer, self).__init__()

        self.fastformer = Match2Match(feat_dims=None)
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.fastformer(correlations)
        out = self.to_out(correlations)
        return out


class ZOrderMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(ZOrderMamba, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        flattened_indices = convert_to_flat_index(featside, featside, featside, featside, generate_morton_curve_indices(featside, featside, featside, featside))
        flattened_indices = torch.LongTensor(flattened_indices).unsqueeze(0)
        self.register_buffer('flattened_indices', flattened_indices)

        original_indices = torch.sort(flattened_indices, dim=1)[1]
        self.register_buffer('original_indices', original_indices)

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        bsz, layers, featside, _, _, _ = correlations.size()

        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        # _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)
        indices = self.flattened_indices.repeat(bsz, 1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        original_indices= self.original_indices.repeat(bsz, 1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out

class ZOrderMamba2D(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(ZOrderMamba2D, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        flattened_indices = convert_to_flat_index_2d(featside, featside, generate_morton_curve_indices_2d(featside, featside))
        flattened_indices = torch.LongTensor(flattened_indices).unsqueeze(0)
        self.register_buffer('flattened_indices', flattened_indices)

        original_indices = torch.sort(flattened_indices, dim=1)[1]
        self.register_buffer('original_indices', original_indices)

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        bsz, layers, featside, _, _, _ = correlations.size()

        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        # _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)
        indices = self.flattened_indices.repeat(bsz * featside * featside, 1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        original_indices= self.original_indices.repeat(bsz * featside * featside, 1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "(b h1 w1) (h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out

class CHM(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(CHM, self).__init__()

        self.to_out = nn.Sequential(
            # Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            Conv4d(in_channels=num_layers, out_channels=1, kernel_size=3, padding=1),
            Rearrange("b 1 h1 w1 h2 w2-> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        out = self.to_out(correlations)
        return out
    
class CHM_multi(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(CHM_multi, self).__init__()

        self.to_out = nn.Sequential(
            # Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            Conv4d(in_channels=num_layers, out_channels=num_layers, kernel_size=3, padding=1),
            nn.Tanh(),
            Conv4d(in_channels=num_layers, out_channels=1, kernel_size=3, padding=1),
            Rearrange("b 1 h1 w1 h2 w2-> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        out = self.to_out(correlations)
        return out


class CHM5(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(CHM5, self).__init__()

        self.to_out = nn.Sequential(
            # Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            Conv4d(in_channels=num_layers, out_channels=1, kernel_size=5, padding=2),
            Rearrange("b 1 h1 w1 h2 w2-> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        out = self.to_out(correlations)
        return out
    
class CHM5_multi(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(CHM5_multi, self).__init__()

        self.to_out = nn.Sequential(
            # Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            Conv4d(in_channels=num_layers, out_channels=num_layers, kernel_size=5, padding=2),
            nn.Tanh(),
            Conv4d(in_channels=num_layers, out_channels=1, kernel_size=5, padding=2),
            Rearrange("b 1 h1 w1 h2 w2-> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        out = self.to_out(correlations)
        return out


class HCC(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(HCC, self).__init__()

        self.consensus_1d = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, num_layers),
            nn.Tanh(),
            nn.Dropout(0.3),
            nn.Linear(num_layers, 1),
            Rearrange(
                "b h1 w1 h2 w2 1-> b h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )

    def forward(self, correlations):
        refined_corr = self.consensus_1d(correlations)
        return refined_corr

class SimpleLinear(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(SimpleLinear, self).__init__()

        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        out = self.to_out(correlations)
        return out

class AscendingMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(AscendingMamba, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out


class DescendingMambaWithPosition(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMambaWithPosition, self).__init__()

        self.num_layers = num_layers + 4
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=self.num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(self.num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

        pe_4d = get_4d_sinusoidal_positional_embedding(featside, featside, 4)
        pe_4d = torch.from_numpy(pe_4d)
        self.register_buffer('pe_4d', rearrange(pe_4d, 'h1 w1 h2 w2 c -> 1 c h1 w1 h2 w2'))

    def forward(self, correlations):
        bsz, layers, featside, _, _, _ = correlations.size()
        pe_4d = self.pe_4d.repeat(bsz, 1,1,1,1,1).type_as(correlations)

        correlations = torch.cat((pe_4d, correlations), dim=1)

        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out


class DescendingMambaWithLearnablePosition(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMambaWithLearnablePosition, self).__init__()

        self.num_layers = num_layers + 4
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=self.num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(self.num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

        pe_4d = get_4d_sinusoidal_positional_embedding(featside, featside, 4)
        pe_4d = torch.from_numpy(pe_4d)
        pe_4d = rearrange(pe_4d, 'h1 w1 h2 w2 c -> 1 c h1 w1 h2 w2')
        self.pe_4d = nn.Parameter(pe_4d, requires_grad=True)  # Make it a learnable parameter


    def forward(self, correlations):
        bsz, layers, featside, _, _, _ = correlations.size()
        pe_4d = self.pe_4d.repeat(bsz, 1,1,1,1,1).type_as(correlations)

        correlations = torch.cat((pe_4d, correlations), dim=1)

        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out, (1,2)


class DescendingMambaMean(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMambaMean, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")
        pre_aggregation = flattened_correlations.clone().detach()

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations.mean(dim=2), dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations
        post_aggregation = correlations.clone().detach()

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out, (pre_aggregation, post_aggregation)


class DescendingMambaPenultimate(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMambaPenultimate, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")
        pre_aggregation = flattened_correlations.clone().detach()

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -2], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations
        post_aggregation = correlations.clone().detach()

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out, (pre_aggregation, post_aggregation)
    

class DescendingMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMamba, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")
        pre_aggregation = flattened_correlations.clone().detach()

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations
        post_aggregation = correlations.clone().detach()

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out, (pre_aggregation, post_aggregation)
    

class DescendingMambaTriple(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMambaTriple, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")
        pre_aggregation = flattened_correlations.clone().detach()

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations
        post_aggregation = correlations.clone().detach()

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out, (pre_aggregation, post_aggregation)


class DescendingMambaDouble(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingMambaDouble, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")
        pre_aggregation = flattened_correlations.clone().detach()

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations
        post_aggregation = correlations.clone().detach()

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out, (pre_aggregation, post_aggregation)

    
class AscendingMamba_bidirectional(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(AscendingMamba_bidirectional, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba1D_bidirectional(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out


class SimpleMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(SimpleMamba, self).__init__()

        self.simplemamba = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c"),
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Rearrange(
                "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.simplemamba(correlations) + correlations
        out = self.to_out(correlations)
        return out

class SimpleMambaBidirectional(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(SimpleMambaBidirectional, self).__init__()

        self.simplemamba = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c"),
            Mamba1D_bidirectional(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Rearrange(
                "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.simplemamba(correlations) + correlations
        out = self.to_out(correlations)
        return out

class PartialMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(PartialMamba, self).__init__()

        self.simplemamba = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c"),
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Rearrange(
                "(b h1 w1) (h2 w2) c -> b c h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.simplemamba(correlations) + correlations
        out = self.to_out(correlations)
        return out


class PartialMambaBidirectional(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(PartialMambaBidirectional, self).__init__()

        self.simplemamba = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c"),
            Mamba1D_bidirectional(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
            Rearrange(
                "(b h1 w1) (h2 w2) c -> b c h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.simplemamba(correlations) + correlations
        out = self.to_out(correlations)
        return out


class AscendingPartialMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(AscendingPartialMamba, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "(b h1 w1) (h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out


class DescendingPartialMamba(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(DescendingPartialMamba, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1, descending=True)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "(b h1 w1) (h2 w2) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out


class AscendingPartialMamba_s2t2s(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(AscendingPartialMamba_s2t2s, self).__init__()

        self.num_layers = num_layers
        self.featside = featside

        self.simplemamba = nn.Sequential(
            Mamba(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        # b c h1 w1 h2 w2 -> b N c
        flattened_correlations = rearrange(correlations, "b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c")

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        # T2S direction
        flattened_correlations = rearrange(correlations, "(b h1 w1) (h2 w2) c -> (b h2 w2) (h1 w1) c", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)

        # Step 2: Sort based on the values of the last channel across the N dimension
        # Get the values and indices based on the last channel
        _, indices = torch.sort(flattened_correlations[:, :, -1], dim=1)

        # Gather the entire tensor based on sorted indices: b N c
        sorted_correlations = torch.gather(flattened_correlations, 1, indices.unsqueeze(2).expand(-1, -1, self.num_layers))
        mamba_correlations = self.simplemamba(sorted_correlations) 

        # If you want to revert to the original unsorted order later, you will need to store the indices used for sorting.
        # To reorder it back to the original order based on the inverse of the sorting indices:
        _, original_indices = torch.sort(indices, dim=1)
        original_order_correlations = torch.gather(mamba_correlations, 1, original_indices.unsqueeze(2).expand(-1, -1, self.num_layers))

        correlations = original_order_correlations + flattened_correlations

        correlations = rearrange(correlations, "(b h2 w2) (h1 w1) c -> b c h1 w1 h2 w2", h1=self.featside, w1=self.featside, h2=self.featside, w2=self.featside)
        out = self.to_out(correlations)
        return out

class PartialPlainMamba2D(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(PartialPlainMamba2D, self).__init__()

        self.simplemamba = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> (b h1 w1) (h2 w2) c"),
            PlainMamba2D(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                # d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
                default_hw_shape=(featside, featside),
            ),
            Rearrange(
                "(b h1 w1) (h2 w2) c -> b c h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.simplemamba(correlations) + correlations
        out = self.to_out(correlations)
        return out


class FullPlainMamba2D(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
    ):
        super(FullPlainMamba2D, self).__init__()

        self.simplemamba = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b (h1 w1 h2 w2) c"),
            PlainMamba2D(
                # This module uses roughly 3 * expand * d_model^2 parameters
                d_model=num_layers,  # Model dimension d_model
                d_state=16,  # SSM state expansion factor
                # d_conv=4,  # Local convolution width
                expand=3,  # Block expansion factor
                default_hw_shape=(featside ** 2, featside ** 2),
            ),
            Rearrange(
                "b (h1 w1 h2 w2) c -> b c h1 w1 h2 w2",
                h1=featside,
                w1=featside,
                h2=featside,
                w2=featside,
            ),
        )
     
        self.to_out = nn.Sequential(
            Rearrange("b c h1 w1 h2 w2 -> b h1 w1 h2 w2 c"),
            nn.Linear(num_layers, 1),
            Rearrange("b h1 w1 h2 w2 1 -> b h1 w1 h2 w2"),
        )

    def forward(self, correlations):
        correlations = self.simplemamba(correlations) + correlations
        out = self.to_out(correlations)
        return out


class CorrelationAggregation(nn.Module):
    def __init__(
        self,
        num_layers,
        featside,
        corrside,
        imside,
    ):
        super(CorrelationAggregation, self).__init__()

        self.chunksize = 768
        self.imside = imside
        self.featside = featside
        self.corrside = corrside

        chunked_layers = num_layers

        num_layers = chunked_layers

        self.correlation_processor = DescendingMamba(num_layers, self.featside)

        # self.correlation_processor = nn.ModuleList([
        #     DescendingMamba(num_layers, self.featside) 
        #     for _ in range(1)
        # ])

    def forward(self, src_feats, trg_feats, epoch, is_train):

        correlations = cosine_similarity_chunkwise(
            src_feats, trg_feats, self.featside, self.chunksize
        )

        correlations = torch.stack(correlations, dim=1)
        correlations = correlations.squeeze(2)

        # b l h1 w1 h2 w2
        b, l, side, _, _, _ = correlations.size()

        refined_corr, (pre_agg, post_agg) = self.correlation_processor(correlations)

        # Geometry upsample
        correlations = interpolate4d(
            tensor4d=refined_corr.squeeze(1), size=[self.corrside] * 2
        )
        correlations = rearrange(correlations, "b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)")

        return correlations, (pre_agg, post_agg)


if __name__ == "__main__":
    pass
