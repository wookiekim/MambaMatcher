import torch
import torch.nn.functional as F
import numpy as np
from torchmetrics import Metric

from utils.helpers import (
    normalise_coordinates,
    scaling_coordinates,
    softmax_with_temperature,
    L2normalization,
)


class ClipLoss(Metric):
    is_differentiable = True

    def __init__(self):
        super().__init__()
        self.logit_scale_exp = (torch.ones([]) * np.log(1 / 0.07)).exp().item()
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, src_feats, trg_feats, src_kps, trg_kps, n_pts, featside):

        for src_feat, trg_feat, src_kp, trg_kp, n_pt in zip(
            src_feats, trg_feats, src_kps, trg_kps, n_pts
        ):
            src_kp = src_kp.t()[:n_pt]
            trg_kp = trg_kp.t()[:n_pt]
            # Compute in both directions for cycle consistency
            source_logits = self.logit_scale_exp * self.batch_cosine_sim(
                src_feat.unsqueeze(0), trg_feat.unsqueeze(0)
            )
            target_logits = self.logit_scale_exp * self.batch_cosine_sim(
                trg_feat.unsqueeze(0), src_feat.unsqueeze(0)
            )

            source_idx = (
                self.points_to_idxs(src_kp, featside).long().to(source_logits.device)
            )
            target_idx = (
                self.points_to_idxs(trg_kp, featside).long().to(target_logits.device)
            )

            loss_source = F.cross_entropy(source_logits[0, source_idx], target_idx)
            loss_target = F.cross_entropy(target_logits[0, target_idx], source_idx)
            loss = (loss_source + loss_target) / 2

            self.loss += loss
            self.count += 1

    def compute(self):
        return self.loss / self.count

    def flatten_feats(self, feats):
        # (b, c, w, h) -> (b, w*h, c)
        b, c, w, h = feats.shape
        feats = feats.view((b, c, -1))
        feats = feats.permute((0, 2, 1))
        return feats

    def normalize_feats(self, feats):
        # (b, w*h, c)
        feats = feats / torch.linalg.norm(feats, dim=-1)[:, :, None]
        return feats

    def batch_cosine_sim(
        self, img1_feats, img2_feats, flatten=True, normalize=True, low_memory=False
    ):
        if flatten:
            img1_feats = self.flatten_feats(img1_feats)
            img2_feats = self.flatten_feats(img2_feats)
        if normalize:
            img1_feats = self.normalize_feats(img1_feats)
            img2_feats = self.normalize_feats(img2_feats)
        if low_memory:
            sims = []
            for img1_feat in img1_feats[0]:
                img1_sims = img1_feat @ img2_feats[0].T
                sims.append(img1_sims)
            sims = torch.stack(sims)[None, ...]
        else:
            sims = torch.matmul(img1_feats, img2_feats.permute((0, 2, 1)))
        return sims

    def points_to_idxs(self, points, load_size):
        points_y = points[:, 0]
        points_y = torch.clip(points_y, 0, load_size[1] - 1)
        points_x = points[:, 1]
        points_x = torch.clip(points_x, 0, load_size[0] - 1)
        idx = load_size[1] * torch.round(points_y) + torch.round(points_x)
        return idx


class GaussianCrossEntropyLoss(Metric):
    is_differentiable = True

    def __init__(self, gau_ker_size=7, softmax_temp=0.04, enable_l2_norm=True):
        super().__init__()
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

        self.gau_ker_size = gau_ker_size
        self.softmax_temp = softmax_temp
        self.enable_l2_norm = enable_l2_norm

    def update(
        self,
        src_featmaps,
        trg_featmaps,
        src_kps,
        trg_kps,
        npts,
        imside,
    ):

        bz, c, h1, w1 = trg_featmaps.shape

        for b in range(bz):

            featmap0 = src_featmaps[b : b + 1].clone()
            featmap1 = trg_featmaps[b : b + 1].clone()
            xy0 = src_kps[b : b + 1].clone()
            xy1 = trg_kps[b : b + 1].clone()
            npt = npts[b].clone()

            # normalize xy0 to [-1, 1] and scale xy1 t0 (h1, w1)
            xy0 = normalise_coordinates(xy0, imside)
            xy1 = scaling_coordinates(xy1, imside, (h1, w1))
            # filter out invalid pointloss_fn
            xy0 = xy0.view(-1, 2)[:npt].unsqueeze(0)  # 1 x N x 2
            xy1 = xy1.view(-1, 2)[:npt].unsqueeze(0)  # 1 x N x 2

            # extract features of xy0
            xy0_feat = F.grid_sample(
                featmap0, xy0.unsqueeze(2), mode="bilinear", align_corners=True
            )  # 1 x c x N x 1
            xy0_feat = xy0_feat.squeeze(-1).permute(0, 2, 1)  # 1 x N x c

            # calculate correlation score
            if self.enable_l2_norm:
                xy0_feat = L2normalization(xy0_feat, dim=-1)
                featmap1 = L2normalization(featmap1, dim=1).reshape(
                    1, c, -1
                )  # 1 x c x (h1w1)
            else:
                featmap1 = featmap1.reshape(1, c, -1)

            xy0_corr = torch.bmm(xy0_feat, featmap1)  # 1 x N x (h1w1)
            xy0_corr = softmax_with_temperature(
                xy0_corr, self.softmax_temp, dim=-1
            ).reshape(1, -1, h1, w1)

            self.loss += self.efficient_gaussian_smoothed_cross_entropy(
                xy0_corr, xy1, self.gau_ker_size
            )

        self.count += bz

    def compute(self):
        return self.loss / self.count

    def efficient_gaussian_smoothed_cross_entropy(self, xy0_corr, xy1, gau_ker_size):
        """
        IN:
            xy0_corr[torch.Tensor](B x N x h2 x w2)
            kps[torch.Tensor](B x N x 2): correspondences, in (x1, y1) in featmap1 scale (h1, w1)
            gau_ker_size[int]: size of gaussian kernel
        """
        B, N, h1, w1 = xy0_corr.shape
        _device = xy0_corr.device

        # use bilinear sampling to extract kernel area
        # find out gaussian kernel convered position
        ind = gau_ker_size // 2
        kx = torch.linspace(-ind, ind, gau_ker_size).to(_device)
        ky = torch.linspace(-ind, ind, gau_ker_size).to(_device)
        ky, kx = torch.meshgrid(ky, kx)
        kernel = torch.stack([kx, ky], dim=-1)
        kernel = (
            kernel.unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1, -1)
        )  # B x N x gau_ker_size x gau_ker_size x 2

        xy1 = (
            xy1.unsqueeze(-2)
            .unsqueeze(-2)
            .expand(-1, -1, gau_ker_size, gau_ker_size, -1)
        )  # B x N x gau_ker_size x gau_ker_size x 2
        xy1 = xy1 + kernel
        mask = (
            (xy1[..., 0] > 0)
            & (xy1[..., 0] < w1 - 1)
            & (xy1[..., 1] > 0)
            & (xy1[..., 1] < h1 - 1)
        )

        # extract value
        xy1 = normalise_coordinates(xy1, (h1, w1)).view(
            -1, gau_ker_size, gau_ker_size, 2
        )
        xy0_corr = xy0_corr.view(-1, h1, w1).unsqueeze(1)
        scores = F.grid_sample(
            xy0_corr, xy1, mode="bilinear", padding_mode="border", align_corners=True
        )
        scores = scores.view(B, N, gau_ker_size, gau_ker_size)

        # multiply kernel with scores
        kernel = self.gaussian_kernel_generator(gau_ker_size, _device)
        kernel = kernel.unsqueeze(0).unsqueeze(0).expand(B, N, -1, -1)
        loss = -(kernel * torch.log(scores) * mask).sum() / (B * N)

        return loss

    def gaussian_kernel_generator(self, size, _device):
        """
        Generate a size x size 2D gaussian kernel
        """
        if size > 1:
            ind = size // 2
            kx = torch.linspace(-ind, ind, size, device=_device)
            ky = torch.linspace(-ind, ind, size, device=_device)

            ky, kx = torch.meshgrid(ky, kx)
            kernel = torch.sqrt(kx**2 + ky**2)

            mu, sigma = 0, ind / 2
            kernel = (
                1
                / (sigma**2 * 2 * np.pi)
                * torch.exp(-1 / 2 * ((kernel - mu) / sigma) ** 2)
            )
        else:
            kernel = torch.ones((1, 1), device=_device)

        return kernel


class EPELoss(Metric):
    is_differentiable = True

    def __init__(self):
        super().__init__()
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, pred_flow, gt_flow):
        EPE_map = torch.norm(gt_flow - pred_flow, 2, 1)
        mask = (gt_flow[:, 0] == 0) & (gt_flow[:, 1] == 0)
        EPE_map = EPE_map[~mask]
        loss = EPE_map.mean()
        count = len(EPE_map)
        self.loss += loss
        self.count += count

    def compute(self):
        return self.loss / self.count


class KeypointL2Loss(Metric):
    is_differentiable = True

    def __init__(self):
        super().__init__()
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, prd_kps, trg_kps, n_pts):
        l2dist = (prd_kps - trg_kps).pow(2).sum(dim=1)
        loss_list = []
        for dist, npt in zip(l2dist, n_pts):
            loss_list.append(dist[:npt].mean())

        loss = torch.stack(loss_list).mean()
        count = len(loss_list)
        self.loss += loss
        self.count += count

    def compute(self):
        return self.loss / self.count


class PercentageCorrectKeypointsPerPoint(Metric):
    is_differentiable = False

    def __init__(self, threshold=0.1):
        super().__init__()
        self.threshold = threshold
        self.add_state("correct", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, prd_kps, batch):
        for idx, (pk, tk) in enumerate(zip(prd_kps, batch["trg_kps"])):
            thres = batch["pckthres"][idx]
            npt = batch["n_pts"][idx]
            correct_dist, correct_ids, incorrect_ids = self.classify_prd(
                pk[:, :npt], tk[:, :npt], thres
            )
            self.correct += correct_ids
            self.count += npt.item()

    def classify_prd(self, prd_kps, trg_kps, pckthres):
        r"""Compute the number of correctly transferred key-points"""
        l2dist = (prd_kps - trg_kps).pow(2).sum(dim=0).pow(0.5)
        thres = pckthres.expand_as(l2dist).float() * self.threshold
        is_correct = torch.le(l2dist, thres)

        correct_pts = is_correct.sum()
        incorrect_pts = len(is_correct) - correct_pts
        correct_dist = l2dist[is_correct]

        return correct_dist, correct_pts, incorrect_pts

    def compute(self):
        return self.correct / self.count


class PercentageCorrectKeypointsPerImage(Metric):
    is_differentiable = True

    def __init__(self, threshold=0.1):
        super().__init__()
        self.threshold = threshold
        self.add_state("pck", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, prd_kps, batch):
        for idx, (pk, tk) in enumerate(zip(prd_kps, batch["trg_kps"])):
            thres = batch["pckthres"][idx]
            npt = batch["n_pts"][idx]

            correct_dist, correct_ids, incorrect_ids = self.classify_prd(
                pk[:, :npt], tk[:, :npt], thres
            )
            self.pck += correct_ids / npt.item()
            self.count += 1

    def classify_prd(self, prd_kps, trg_kps, pckthres):
        r"""Compute the number of correctly transferred key-points"""
        l2dist = (prd_kps - trg_kps).pow(2).sum(dim=0).pow(0.5)
        thres = pckthres.expand_as(l2dist).float() * self.threshold
        is_correct = torch.le(l2dist, thres)

        correct_pts = is_correct.sum()
        incorrect_pts = len(is_correct) - correct_pts
        correct_dist = l2dist[is_correct]

        return correct_dist, correct_pts, incorrect_pts

    def compute(self):
        return self.pck / self.count


class SmoothLoss(Metric):
    is_differentiable = True

    def __init__(self):
        super().__init__()
        self.add_state("loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, smoothness):
        b, c, h, w = smoothness.size()
        loss = torch.sum(smoothness) / (b * h * w)

        self.loss += loss
        self.count += b

    def compute(self):
        return self.loss / self.count
