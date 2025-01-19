import torch
import torch.nn as nn
import torch.nn.functional as F
from models.modules import SharedMLP1D
from pytorch3d.transforms import quaternion_multiply


class Translation(nn.Module):
    def __init__(self, d_prim):
        super(Translation, self).__init__()
        self.trans = nn.Sequential(
            SharedMLP1D(channels=[d_prim, 128, 64]),
            nn.Conv1d(64, 3, (1,))
        )

    def forward(self, feats_prim, trans_bias):
        return (torch.tanh(self.trans(feats_prim)) * 0.2 + trans_bias).transpose(-1, -2)


class Rotation(nn.Module):
    def __init__(self, d_prim):
        super(Rotation, self).__init__()
        self.rotate = nn.Sequential(
            SharedMLP1D(channels=[d_prim, 128, 64]),
            nn.Conv1d(64, 4, (1,)),
        )

        self.mirror = nn.Sequential(
            SharedMLP1D(channels=[d_prim, 128, 64]),
            nn.Conv1d(64, 4, (1,)),
        )

    def forward(self, feats_prim_pos, feats_prim_geo, prim_type):
        if prim_type == 'cube':
            tau = 1
        elif prim_type == 'sq':
            tau = 0.5
        else:
            tau = 0.1
        mirror_actions = F.gumbel_softmax(self.mirror(feats_prim_pos + feats_prim_geo), dim=1, tau=tau, hard=True).transpose(-1, -2)
        rotate = F.normalize(self.rotate(feats_prim_pos), p=2, dim=1).transpose(-1, -2)
        return quaternion_multiply(rotate, mirror_actions)


class Size(nn.Module):
    def __init__(self, d_prim):
        super(Size, self).__init__()
        self.size = nn.Conv1d(d_prim, 3, (1,))

    def forward(self, feats_prim_pos):
        return (0.8 * torch.sigmoid(self.size(feats_prim_pos)) + 0.02).transpose(-1, -2)


class Shape(nn.Module):
    def __init__(self, d_prim):
        super(Shape, self).__init__()
        self.shape = nn.Conv1d(d_prim, 2, (1,))

    def forward(self, feats_prim_pos):
        return (0.8 * torch.sigmoid(self.shape(feats_prim_pos)) + 0.2).transpose(-1, -2)


class Tapering(nn.Module):
    def __init__(self, d_prim):
        super(Tapering, self).__init__()
        self.taper = nn.Conv1d(d_prim, 2, (1,))

    def forward(self, feats_prim_pos):
        return (0.9 * torch.tanh(self.taper(feats_prim_pos))).transpose(-1, -2)


class Bending(nn.Module):
    def __init__(self, d_prim):
        super(Bending, self).__init__()
        self.bend_k = nn.Conv1d(d_prim, 1, (1,))

        self.bend_a = nn.Conv1d(d_prim, 1, (1,))

    def forward(self, feats_prim_pos):
        bend_k = 0.74 * torch.sigmoid(self.bend_k(feats_prim_pos)) + 0.01
        bend_a = torch.pi * torch.sigmoid(self.bend_a(feats_prim_pos)) - torch.pi / 2

        return torch.cat([bend_k, bend_a], dim=1).transpose(-1, -2)


class DecoderGeo(nn.Module):
    def __init__(self, dim):
        super(DecoderGeo, self).__init__()

        self.size = Size(dim)
        self.shape = Shape(dim)
        self.taper = Tapering(dim)
        self.bend = Bending(dim)

    def forward(self, feats_prim_geo, prim_type):
        assert prim_type in ['cube', 'sq', 'dsq']
        size = self.size(feats_prim_geo)
        with torch.set_grad_enabled(prim_type in ['sq', 'dsq']):
            shape = self.shape(feats_prim_geo)

        with torch.set_grad_enabled(prim_type == 'dsq'):
            taper = self.taper(feats_prim_geo)
            bend = self.bend(feats_prim_geo)
        geoms_sq = torch.cat([size, shape, taper, bend], dim=-1)
        return geoms_sq  # [bn, n_sq, d_sq]


class DecoderPos(nn.Module):
    def __init__(self, dim):
        super(DecoderPos, self).__init__()

        self.trans = Translation(dim)
        self.rotate = Rotation(dim)

    def forward(self, feats_prim_pos, feats_prim_geo, trans_bias, prim_type):
        trans = self.trans(feats_prim_pos, trans_bias)
        rotate = self.rotate(feats_prim_pos, feats_prim_geo, prim_type)
        params_pos = torch.concat([trans, rotate], dim=-1)
        return params_pos


if __name__ == "__main__":
    bn, n_prim, d_feats = 3, 16, 128
    feats_pos = torch.rand(bn, d_feats, n_prim).cuda()
    feats_geo = torch.rand(bn, d_feats, n_prim).cuda()
    trans_bias = torch.randn(bn, 3, n_prim).cuda()

    dec_pos = DecoderPos(dim=d_feats).cuda()
    dec_geo = DecoderGeo(dim=d_feats).cuda()

    params_geo = dec_geo(feats_geo,'dsq')
    params_pos = dec_pos(feats_pos, feats_geo, trans_bias, 'dsq')