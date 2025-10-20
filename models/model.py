import functools
from operator import add
import numpy as np
from einops import rearrange, repeat

import torch
import pytorch_lightning as pl

import models.backbone as resnet
from models.extractor_dino import ViTExtractor

from models.correlation_aggregation import CorrelationAggregation
from models.feature_aggregation import (
    SelfAttention, # 16
    SelfCrossAttention, # 12
    ConcatSelfAttention, # 16
    Conv1x1d, # 32
    Conv1x1d_CrossAttn, # 12
    Conv2D_k3, # 30
    Conv2D_k3_CrossAttn, # 12
    Conv2D_k5, # 28
    Conv2D_k5_CrossAttn,
    MambaFeat,
    MambaFeat_CrossAttn,
    SimbaFeat,
    SimbaFeat_CrossAttn,
    MambaFeatBidirectional,
    MambaFeatZOrdering
)

from utils.metrics import (
    ClipLoss,
    GaussianCrossEntropyLoss,
    EPELoss,
    KeypointL2Loss,
    PercentageCorrectKeypointsPerPoint,
    PercentageCorrectKeypointsPerImage,
)

from utils.visualize import *

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import time


class Matcher(pl.LightningModule):
    def __init__(self, backbone='dinov2_vitb14', luse=None, jump_size=14, corr_upsample_size=1, imside=560):
        super(Matcher, self).__init__()

        # save hyperparameters to checkpoint
        self.save_hyperparameters()

        self.luse = luse
        self.imside = imside
        self.backbone_name = backbone

        if self.backbone_name == "resnet101":
            self.backbone = resnet.resnet101(pretrained=True)
            nbottlenecks = [3, 4, 23, 3]
            if sum(luse) == 9:
                self.feat_ids = list(range(4, 34))

            ct = 0
            for child in self.backbone.children():
                ct += 1
                if ct < 7:
                    for param in child.parameters():
                        param.requires_grad = False

            self.bottleneck_ids = functools.reduce(
                add, list(map(lambda x: list(range(x)), nbottlenecks))
            )  # [0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 0, 1, 2]
            self.layer_ids = functools.reduce(
                add, [[i + 1] * x for i, x in enumerate(nbottlenecks)]
            )  # [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4]

            self.feature_extractor = resnet.extract_bottleneck_features

            self.featside = self.imside // jump_size
            self.corrside = self.featside * corr_upsample_size
            self.upsample_size = [self.corrside] * 2

            self.num_layers = len(self.feat_ids)

        elif self.backbone_name == "dinov2_vits14" or self.backbone_name == "dinov2_vitb14":
            self.extractor = ViTExtractor(self.backbone_name, stride=14)
            self.backbone = self.extractor.model
            # for facet in ['key', 'query', 'value', 'token']:
            self.facet = ['value', 'token']
            self.dino_layers = [4, 5, 6, 7, 8, 9, 10, 11]
            self.feature_extractor = self.extractor.extract_descriptors

            self.feature_aggregation = Conv2D_k5(channels=768 if self.backbone_name == "dinov2_vitb14" else 384)
            
            self.featside = self.imside // 14 # stride is fixed to 14
            self.corrside = self.featside * corr_upsample_size
            self.upsample_size = [self.corrside] * 2

            self.num_layers = len(self.dino_layers) * 2
        else:
            raise NotImplementedError

        self.correlation_aggregation = CorrelationAggregation(
            self.num_layers, self.featside, self.corrside, self.imside
        )

        grid_x = (
            torch.linspace(-1, 1, self.corrside)
            .view(1, -1)
            .repeat(self.corrside, 1)
            .view(1, 1, -1)
        )
        self.register_buffer("grid_x", grid_x)

        grid_y = (
            torch.linspace(-1, 1, self.corrside)
            .view(-1, 1)
            .repeat(1, self.corrside)
            .view(1, 1, -1)
        )
        self.register_buffer("grid_y", grid_y)

        x = torch.arange(0, self.corrside).float()
        self.register_buffer("x", x)

        y = torch.arange(0, self.corrside).float()
        self.register_buffer("y", y)

        grid = torch.stack(
            list(
                reversed(
                    torch.meshgrid(
                        torch.linspace(-1, 1, self.corrside),
                        torch.linspace(-1, 1, self.corrside),
                    )
                )
            )
        ).permute(1, 2, 0)
        self.register_buffer("grid", grid)

        self.cliploss = ClipLoss()
        self.gaussianceloss = GaussianCrossEntropyLoss(
            gau_ker_size=7, softmax_temp=0.04
        )
        self.l2loss = KeypointL2Loss()
        self.pck_point = PercentageCorrectKeypointsPerPoint(threshold=0.1)
        self.pck_image05 = PercentageCorrectKeypointsPerImage(threshold=0.05)
        self.pck_image10 = PercentageCorrectKeypointsPerImage(threshold=0.10)
        self.pck_image15 = PercentageCorrectKeypointsPerImage(threshold=0.15)

        self.latency = []

    def forward(self, src_img, trg_img, epoch, is_train):
        if self.backbone_name == "resnet101":
            # list of B C H W
            src_feats, trg_feats = self.feature_extractor(self.backbone, self.bottleneck_ids, self.layer_ids, self.feat_ids, src_img, trg_img) 
        elif self.backbone_name == "dinov2_vits14" or self.backbone_name == "dinov2_vitb14":
            # Tensor of B N (H W) C
            with torch.no_grad():
                stacked_src_feat = torch.cat((src_img, trg_img), dim=0)
                feats = self.feature_extractor(stacked_src_feat, self.dino_layers, self.facet)
                src_feats, trg_feats = feats[:src_img.size(0)], feats[src_img.size(0):]
    
            b, n, _, c = src_feats.shape
            src_feats = rearrange(src_feats, 'B N (H W) C -> (B N) C H W', H=self.featside, W=self.featside)
            trg_feats = rearrange(trg_feats, 'B N (H W) C -> (B N) C H W', H=self.featside, W=self.featside)
            src_feats, trg_feats = self.feature_aggregation(src_feats, trg_feats)
            src_feats = rearrange(src_feats, '(B N) C H W -> N B C H W', B=b, N=n)
            trg_feats = rearrange(trg_feats, '(B N) C H W -> N B C H W', B=b, N=n)

        correlation_ts, (pre_corr, post_corr) = self.correlation_aggregation(
            src_feats, trg_feats, epoch, is_train
        )
        return correlation_ts, (pre_corr, post_corr)


    def training_step(self, batch, batch_idx):
        src_img, trg_img, gt_flow = batch["src_img"], batch["trg_img"], batch["flow"]
        correlation_ts, _ = self.forward(
            src_img, trg_img, self.current_epoch, is_train=True
        )
        src_kps, trg_kps, n_pts = batch["src_kps"], batch["trg_kps"], batch["n_pts"]

        # Transfer key-points (weighted average)
        prd_trg_kps = self.transfer_kps_diff(
            correlation_ts,
            src_kps,
            n_pts,
            normalized=False,
            is_train=False,
        )

        # Evaluate predictions
        pck_per_image = self.pck_image10(self.unnormalize_kps(prd_trg_kps), batch)

        # Compute valid loss
        l2loss = self.l2loss(
            prd_kps=prd_trg_kps, trg_kps=self.normalize_kps(trg_kps), n_pts=n_pts
        )

        self.log_dict(
            {
                "train_L2loss": l2loss,
                "train_pck_per_image": pck_per_image,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=n_pts.shape[0],
            sync_dist=True,
        )

        loss = l2loss

        return loss

    def validation_step(self, batch, batch_idx):
        src_img, trg_img, gt_flow = batch["src_img"], batch["trg_img"], batch["flow"]
        correlation_ts, _ = self.forward(
            src_img, trg_img, self.current_epoch, is_train=True
        )
        src_kps, trg_kps, n_pts = batch["src_kps"], batch["trg_kps"], batch["n_pts"]

        # Transfer key-points (weighted average)
        prd_trg_kps = self.transfer_kps_diff(
            correlation_ts,
            src_kps,
            n_pts,
            normalized=False,
            is_train=False,
        )

        pck_per_image05 = self.pck_image05(self.unnormalize_kps(prd_trg_kps), batch)
        pck_per_image10 = self.pck_image10(self.unnormalize_kps(prd_trg_kps), batch)
        pck_per_image15 = self.pck_image15(self.unnormalize_kps(prd_trg_kps), batch)

        l2loss = self.l2loss(
            prd_kps=prd_trg_kps, trg_kps=self.normalize_kps(trg_kps), n_pts=n_pts
        )

        self.log_dict(
            {
                "val_L2loss": l2loss,
                "val_pck_per_image05": pck_per_image05,
                "val_pck_per_image10": pck_per_image10,
                "val_pck_per_image15": pck_per_image15,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=n_pts.shape[0],
            sync_dist=True,
        )

    def test_step(self, batch, batch_idx):
        src_img, trg_img, gt_flow = batch["src_img"], batch["trg_img"], batch["flow"]

        start_time = time.time_ns()
        correlation_ts, (pre_corr, post_corr) = self.forward(
            src_img, trg_img, self.current_epoch, is_train=True
        )
        src_kps, trg_kps, n_pts = batch["src_kps"], batch["trg_kps"], batch["n_pts"]

        # idx_list=[10021,10119,10195,10219,10239,10256,10372,10392,10483,10525,10577,10627,10696,10700,10741,10746,1148,1166,11848,12094,12173,124,1257,1382,138,1568,1646,1801,2140,2161,2257,228,2292,2465,254,2552,25,2622,2844,362,3650,3660,3669,3670,3671,3675,3676,3677,3698,380,4017,4067,4179,4204,4417,4450,4455,4461,4534,4539,4543,4546,4552,4565,4617,4655,4697,4710,4749,4771,4785,4820,4821,4903,5446,5486,5568,5621,5792,5911,5920,5941,6019,6043,6046,6059,6064,6065,6067,6214,6339,6384,673,684,6951,7220,7227,7365,7561,7911,7946,7960,7972,7973,7982,7998,8101,8122,816,8227,8247,8272,8311,8320,8356,8435,8515,8541,8557,8559,8573,8599,8656,8671,8680,8786,878,8805,8830,8956,9005,9073,9105,9108,9136,9142,9174,9175,9208,9218,9354,9361,9364,9450,9454,9675,9781,9782,9787,9788,9797,9798,97,9802,9803,9805,9822,9875]

        # if batch_idx in idx_list:
        #     output_mamba_visualizations(src_img[0], trg_img[0], src_kps[0], trg_kps[0], n_pts[0], pre_corr, post_corr, correlation_ts, batch_idx)

        # Transfer key-points (weighted average)
        prd_trg_kps = self.transfer_kps_diff(
            correlation_ts,
            src_kps,
            n_pts,
            normalized=False,
            is_train=False,
        )
        end_time = time.time_ns()
        self.latency.append((end_time - start_time) / 1e6)
        print("latency till now: ", sum(self.latency)/len(self.latency))

        pck_per_image05 = self.pck_image05(self.unnormalize_kps(prd_trg_kps), batch)
        pck_per_image10 = self.pck_image10(self.unnormalize_kps(prd_trg_kps), batch)
        pck_per_image15 = self.pck_image15(self.unnormalize_kps(prd_trg_kps), batch)

        # if pck_per_image10 < 0.6:
        #     output_qualitative_results(src_img[0], trg_img[0], src_kps[0], trg_kps[0], self.unnormalize_kps(prd_trg_kps)[0], n_pts[0], batch_idx)

        l2loss = self.l2loss(
            prd_kps=prd_trg_kps, trg_kps=self.normalize_kps(trg_kps), n_pts=n_pts
        )

        self.log_dict(
            {
                "test_L2loss": l2loss,
                "test_pck_per_image05": pck_per_image05,
                "test_pck_per_image10": pck_per_image10,
                "test_pck_per_image15": pck_per_image15,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=n_pts.shape[0],
            sync_dist=True,
        )


    def configure_optimizers(self):
        if 'resnet' in self.backbone_name:
            optimizer = optim.Adam(
                [
                    {
                        "params": self.correlation_aggregation.parameters(),
                        "lr": 1e-3,
                    },
                    {
                        "params": self.backbone.parameters(),
                        "lr": 1e-5,
                    },
                ]
            )
        elif 'dinov2' in self.backbone_name:
            optimizer = optim.Adam(
                [
                    {
                        "params": self.correlation_aggregation.parameters(),
                        "lr": 1e-3,
                    },
                    {
                        "params": self.feature_aggregation.parameters(),
                        "lr": 1e-3,
                    },
                    # {
                    #     "params": self.backbone.parameters(),
                    #     "lr": 1e-5,
                    # },
                ]
            )
        return optimizer

    def transfer_kps_diff(
        self, confidence_ts, src_kps, n_pts, normalized, is_train=False
    ):
        r"""Transfer keypoints by weighted average"""
        if is_train:
            thres = 0.1
        else:
            thres = 0.05

        if not normalized:
            src_kps = self.normalize_kps(src_kps)
        confidence_ts = self.apply_gaussian_kernel(confidence_ts)

        pdf = F.softmax(confidence_ts, dim=2)
        prd_x = (pdf * self.grid_x).sum(dim=2)
        prd_y = (pdf * self.grid_y).sum(dim=2)

        prd_kps = []
        for idx, (x, y, src_kp, np) in enumerate(zip(prd_x, prd_y, src_kps, n_pts)):
            max_pts = src_kp.size()[1]
            prd_xy = torch.stack([x, y]).t()

            src_kp = src_kp[:, :np].t()
            attmap = self.attentive_indexing(src_kp, thres).view(np, -1)
            prd_kp = (prd_xy.unsqueeze(0) * attmap.unsqueeze(-1)).sum(dim=1).t()
            pads = torch.zeros((2, max_pts - np)).to(prd_kp.device) - 2
            prd_kp = torch.cat([prd_kp, pads], dim=1)
            prd_kps.append(prd_kp)

        return torch.stack(prd_kps)

    def apply_gaussian_kernel(self, corr, sigma=10):
        bsz, side, side = corr.size()

        center = corr.max(dim=2)[1]
        center_y = torch.div(center, self.corrside, rounding_mode="floor")
        center_x = center % self.corrside

        y = self.y.view(1, 1, self.corrside).repeat(
            bsz, center_y.size(1), 1
        ) - center_y.unsqueeze(2)
        x = self.x.view(1, 1, self.corrside).repeat(
            bsz, center_x.size(1), 1
        ) - center_x.unsqueeze(2)

        y = y.unsqueeze(3).repeat(1, 1, 1, self.corrside)
        x = x.unsqueeze(2).repeat(1, 1, self.corrside, 1)

        gauss_kernel = torch.exp(-(x.pow(2) + y.pow(2)) / (2 * sigma**2))
        filtered_corr = gauss_kernel * corr.view(bsz, -1, self.corrside, self.corrside)

        filtered_corr = filtered_corr.view(bsz, side, side)

        return filtered_corr

    def attentive_indexing(self, kps, thres):
        r"""kps: normalized keypoints x, y (N, 2)
        returns attentive index map(N, spatial_side, spatial_side)
        """
        nkps = kps.size(0)
        kps = kps.view(nkps, 1, 1, 2)

        eps = 1e-5
        attmap = (
            (self.grid.unsqueeze(0).repeat(nkps, 1, 1, 1) - kps)
            .pow(2)
            .sum(dim=3)
        )
        attmap = (attmap + eps).pow(0.5)
        attmap = (thres - attmap).clamp(min=0).view(nkps, -1)
        attmap = attmap / (attmap.sum(dim=1, keepdim=True) + eps)
        attmap = attmap.view(nkps, self.corrside, self.corrside)

        return attmap

    def flow2kps(self, trg_kps, flow, n_pts, upsample_size=(256, 256)):
        _, _, h, w = flow.size()
        flow = F.interpolate(flow, upsample_size, mode="bilinear") * (
            upsample_size[0] / h
        )

        src_kps = []
        for trg_kps, flow, n_pts in zip(trg_kps.long(), flow, n_pts):
            size = trg_kps.size(1)

            kp = torch.clamp(trg_kps.narrow_copy(1, 0, n_pts), 0, upsample_size[0] - 1)
            estimated_kps = kp + flow[:, kp[1, :], kp[0, :]]
            estimated_kps = torch.cat(
                (estimated_kps, torch.ones(2, size - n_pts, device=self.device) * -1), dim=1
            )
            src_kps.append(estimated_kps)

        return torch.stack(src_kps)

    def normalize_kps(self, kps_, imside=None):
        kps = kps_.clone().detach()
        if imside is None:
            kps[kps != -2] -= self.imside // 2
            kps[kps != -2] /= self.imside // 2
        else:
            kps[kps != -2] -= imside // 2
            kps[kps != -2] /= imside // 2
        return kps

    def unnormalize_kps(self, kps_, imside=None):
        kps = kps_.clone().detach()
        if imside is None:
            kps[kps != -2] *= self.imside // 2
            kps[kps != -2] += self.imside // 2
        else:
            kps[kps != -2] *= imside // 2
            kps[kps != -2] += imside // 2
        return kps