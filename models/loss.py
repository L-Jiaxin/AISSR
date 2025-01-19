import torch
from pytorch3d.ops.knn import knn_points

EPS = 1e-16


def chamfer_distance_euc(xyz1, xyz2, return_loss=True):
    assert xyz1.ndim == xyz2.ndim == 3
    cham1_l2 = knn_points(xyz1, xyz2, K=1).dists[..., 0]
    cham2_l2 = knn_points(xyz2, xyz1, K=1).dists[..., 0]

    cham1 = (cham1_l2 + EPS).sqrt()
    cham2 = (cham2_l2 + EPS).sqrt()

    if return_loss:
        cham1 = cham1.mean()
        cham2 = cham2.mean()

        return cham1 + cham2
    else:
        return cham1, cham2


class PC2PrimLoss(torch.nn.Module):
    def __init__(self):
        super(PC2PrimLoss, self).__init__()

    def forward(self, xyz_sample, xyz_input):
        bn, n_point, d = xyz_input.shape
        _, n_prim, n_sample, _ = xyz_sample.shape
        bn_new = bn * n_prim

        pc1 = xyz_sample.view(bn_new, n_sample, d)
        pc2 = xyz_input.unsqueeze(1).expand(bn, n_prim, n_point, d)
        pc2 = pc2.contiguous().view(bn_new, n_point, d)

        cham = knn_points(pc2, pc1, K=1).dists.view(bn, n_prim, n_point).amin(dim=1).sqrt()

        ls_global = cham.mean(dim=1).sum()
        return ls_global


class Prim2PCLoss(torch.nn.Module):
    def __init__(self, delta=0.1):
        super(Prim2PCLoss, self).__init__()
        self.delta = delta

    def forward(self, xyz_sample, xyz_input):
        bn, n_prim, n_sample, d = xyz_sample.shape
        cham = knn_points(xyz_sample.view(bn, -1, d), xyz_input, K=1).dists.reshape(bn, n_prim, n_sample).sqrt()
        loss = cham.mean(2).mean(1)
        loss = loss.sum()
        return loss


class AntiAnchorLoss(torch.nn.Module):
    def __init__(self):
        super(AntiAnchorLoss, self).__init__()

    def forward(self, xyz_sample, xyz_input):
        bn, _, d = xyz_input.shape
        xyz_sample = xyz_sample.reshape(bn, -1, d)

        cham1, cham2 = chamfer_distance_euc(xyz_sample, xyz_input, return_loss=False)
        dist = torch.max(cham1.amax(dim=-1), cham2.amax(dim=-1))
        loss = dist.sum()
        return loss


class AntiCollapseLoss(torch.nn.Module):
    def __init__(self, delta=0.05):
        super(AntiCollapseLoss, self).__init__()
        self.delta = delta

    def forward(self, xyz_sample1, xyz_sample2, xyz_input, assignments):
        bn, n_point, d = xyz_input.shape
        _, n_prim, n_sample, _ = xyz_sample1.shape
        bn_new = bn * n_prim

        xyz_sample1 = xyz_sample1.view(bn_new, n_sample, d)
        xyz_sample2 = xyz_sample2.view(bn_new, n_sample, d)
        xyz_input = xyz_input.unsqueeze(1).expand(bn, n_prim, n_point, d).reshape(bn_new, n_point, d)
        cham1 = knn_points(xyz_input, xyz_sample1, K=1).dists.reshape(bn, n_prim, n_point).sqrt()
        cham2 = knn_points(xyz_input, xyz_sample2, K=1).dists.reshape(bn, n_prim, n_point).sqrt()

        mask1 = cham1 > self.delta
        mask2 = cham2 > self.delta
        cham1 = cham1 * mask1
        cham2 = cham2 * mask2

        loss = ((cham1 + cham2) / 2 * assignments).sum() / n_point
        return loss


class CompactnessLoss(torch.nn.Module):
    def __init__(self):
        super(CompactnessLoss, self).__init__()

    def forward(self, assignment):
        loss = (assignment.sum(-1) / assignment.shape[-1] + 0.01).sqrt().mean(1).pow(2).sum()
        return loss


class AlignmentLoss(torch.nn.Module):
    def __init__(self):
        super(AlignmentLoss, self).__init__()

    def forward(self, assignment_i, assignment_s, weights_attn):
        weights_attn_hard = torch.eq(weights_attn, weights_attn.amax(dim=1, keepdim=True)).float().detach()
        assignment_s_pseudo = torch.matmul(weights_attn_hard, assignment_i)
        ls = torch.nn.functional.mse_loss(assignment_s, assignment_s_pseudo, reduction='none').mean(dim=(1, 2)).sum()
        return ls
