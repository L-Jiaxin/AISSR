import torch
from sparsemax import Sparsemax
from models.modules import SharedMLP1D


class Membership(torch.nn.Module):
    def __init__(self, dim, num, b_sparse):
        super(Membership, self).__init__()

        self.membership = torch.nn.Sequential(
            SharedMLP1D(channels=[dim, 64]),
            torch.nn.Conv1d(64, num, (1,)),
        )

        self.funcs = Sparsemax(dim=1) if b_sparse else torch.nn.Softmax(dim=1)

    def forward(self, feats_sample):
        memberships = self.membership(feats_sample)  # [B, M, N]

        assigns = self.funcs(memberships)  # [B, M, N]
        weights = self.funcs(memberships.transpose(1, 2))  # [B, N, M]

        feats_centroid = torch.matmul(feats_sample, weights)  # [B, D, M]
        return assigns, weights, feats_centroid


if __name__ == "__main__":
    bn, n_sq, n_point, d_point = 2, 16, 2000, 192

    xyz_input = torch.rand(bn, n_point, 3).cuda()
    feats_point = torch.rand(bn, d_point, n_point).cuda()

    model = Membership(dim=d_point, num=n_sq, b_sparse=True).cuda()
    assigns, weights, feats_centroid = model(feats_point)

