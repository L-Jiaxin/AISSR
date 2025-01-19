import os
import torch
import numpy as np
from models import loss as ls
import torch.nn.functional as F
from lightning import LightningModule
from utils.primitive import sample_prim
from models.PointNet2 import PointNet2
from models.Membership import Membership
from models.Decoder import DecoderPos, DecoderGeo
from utils.FileRW import save_results, check_and_create_dirs

class AISSR_PL(LightningModule):
    def __init__(self, args):
        super(AISSR_PL, self).__init__()

        self.save_hyperparameters(args)
        self.d_geo = self.hparams.d_point // 2
        self.prim_type = 'cube'

        self.encoder = PointNet2(d_point=self.hparams.d_point)
        self.dec_pos = DecoderPos(dim=self.d_geo)
        self.dec_geo = DecoderGeo(dim=self.d_geo)

        self.membership_i = Membership(dim=self.d_geo, num=self.hparams.n_prim, b_sparse=self.hparams.b_sparse)
        self.membership_s = Membership(dim=self.d_geo, num=self.hparams.n_semantic, b_sparse=self.hparams.b_sparse)

        self.ls_hd = ls.AntiAnchorLoss()
        self.ls_g = ls.PC2PrimLoss()
        self.ls_l = ls.Prim2PCLoss()
        self.ls_wd = ls.AntiCollapseLoss()
        self.ls_c = ls.CompactnessLoss()
        self.ls_a = ls.AlignmentLoss()

    def forward(self, xyz_input):
        device = xyz_input.device

        feats_point_pos, feats_point_geo = self.encoder(xyz_input)

        assigns_instance, weights_pos, feats_prim_pos = self.membership_i(feats_point_pos)
        assigns_semantic, weights_geo, feats_semantic = self.membership_s(feats_point_geo)

        trans_bias = torch.matmul(xyz_input.transpose(1, 2), weights_pos)
        feats_prim_geo_i = torch.matmul(feats_point_geo, weights_pos)

        bn, d_prim, n_semantic = feats_semantic.shape

        if self.hparams.b_adaptive_T:
            feats_semantic_normed = F.normalize(feats_semantic, dim=1)
            eyes = torch.eye(n_semantic, device=device)[None].expand(bn, -1, -1)
            t = F.mse_loss(torch.matmul(feats_semantic_normed.transpose(1, 2), feats_semantic_normed), eyes)
        else:
            t = 1

        weights_attn = torch.matmul(feats_prim_geo_i.transpose(1, 2), feats_semantic)
        weights_attn = torch.softmax(weights_attn / np.sqrt(d_prim) / t, dim=-1).transpose(1, 2)

        feats_prim_geo_s = torch.matmul(feats_semantic, weights_attn)

        geometries_i = self.dec_geo(feats_prim_geo_i, self.prim_type)
        geometries_s = self.dec_geo(feats_prim_geo_s, self.prim_type)
        geometries_r = self.dec_geo(feats_semantic, self.prim_type)

        postures = self.dec_pos(feats_prim_pos, feats_prim_geo_i, trans_bias, self.prim_type)

        #### existing
        existence = torch.eq(assigns_instance, assigns_instance.amax(dim=1, keepdim=True)).float().sum(2)
        existence = (existence > self.hparams.n_exist_low_bound).to(torch.float32).unsqueeze(-1)

        vectors_prim_i = torch.concat([postures, geometries_i, existence], dim=-1)
        vectors_prim_s = torch.concat([postures, geometries_s, existence], dim=-1)

        return vectors_prim_i, vectors_prim_s, assigns_instance, assigns_semantic, weights_attn, geometries_r

    def training_step(self, batch, batch_idx):

        if self.current_epoch < self.hparams.cube_epochs:
            self.prim_type = 'cube'
        elif self.current_epoch < (self.hparams.cube_epochs + self.hparams.sq_epochs):
            self.prim_type = 'sq'
        else:
            self.prim_type = 'dsq'

        xyz_input = batch[0]
        vectors_prim_i, vectors_prim_s, assigns_instance, assigns_semantic, weights_attn = self(xyz_input)[:5]

        xyz_sample_i = sample_prim(
            vectors=vectors_prim_i, prim_type=self.prim_type, n_sample=self.hparams.n_sample, output='pc'
        )
        xyz_sample_s = sample_prim(
            vectors=vectors_prim_s, prim_type=self.prim_type, n_sample=self.hparams.n_sample, output='pc'
        )

        w_c = (self.hparams.w['c'][1]) if (self.current_epoch < self.hparams.cube_epochs) else self.hparams.w['c'][0]
        w_wd = (self.hparams.w['wd'][1]) if (self.current_epoch < self.hparams.cube_epochs) else self.hparams.w['wd'][0]

        tqdm = {}
        tqdm['hd'] = self.hparams.w['hd'] * self.ls_hd(xyz_sample_s, xyz_input) \
            if self.current_epoch < self.hparams.hd_epochs else 0
        tqdm['g'] = self.hparams.w['rec'] * (self.ls_g(xyz_sample_i, xyz_input) + self.ls_g(xyz_sample_s, xyz_input)) / 4
        tqdm['l'] = self.hparams.w['rec'] * (self.ls_l(xyz_sample_i, xyz_input) + self.ls_l(xyz_sample_s, xyz_input)) / 4
        tqdm['a'] = self.hparams.w['a'] * self.ls_a(assigns_instance, assigns_semantic, weights_attn)
        tqdm['wd'] = w_wd * self.ls_wd(xyz_sample_i, xyz_sample_s, xyz_input, assigns_instance)
        tqdm['c'] = w_c * self.ls_c(assigns_instance)

        loss = sum(tqdm.values())
        tqdm['lr'] = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log_dict(tqdm, prog_bar=True)
        return loss

    def configure_optimizers(self):
        max_epochs = self.hparams.cube_epochs + self.hparams.sq_epochs + self.hparams.dsq_epochs
        optimizer = torch.optim.AdamW(self.trainer.model.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=self.hparams.eta_min)
        return [optimizer], [scheduler]

    def on_fit_end(self):
        save_path = os.path.join(self.hparams.save_dir, 'checkpoint', "torch_model.pth")
        torch.save(self.state_dict(), save_path)

    def validation_step(self, batch, batch_idx):
        val_xyz, val_file_names = batch
        save_path = [str(os.path.join(self.hparams.save_dir, 'process', file_name)) for file_name in val_file_names]
        check_and_create_dirs(save_path)
        self.outputs(xyz_input=val_xyz, save_path=save_path, id=self.current_epoch + 1)

    def predict_step(self, batch, batch_idx):
        xyz_input, index_abs = batch
        save_path = os.path.join(self.hparams.save_dir, 'final')
        self.outputs(xyz_input=xyz_input, save_path=save_path, id=index_abs.item())

    def outputs(self, xyz_input, save_path, id):
        assert xyz_input.ndim == xyz_input.shape[-1] == 3

        bn = xyz_input.shape[0]
        device = xyz_input.device
        id = id if isinstance(id, list) else [id] * bn
        save_path = save_path if isinstance(save_path, list) else [save_path] * bn

        vectors_prim_i, vectors_prim_s, assigns_instance, assigns_semantic, weights_attn, geometries_r = self(xyz_input)

        # Repeatable parts
        postures, existence = vectors_prim_i[:, :, :7], vectors_prim_i[:, :, -1:]
        index = weights_attn.max(dim=1).indices.unsqueeze(-1).expand(-1, -1, geometries_r.size(-1))
        geometries_r_selected = torch.gather(geometries_r, 1, index)
        vectors_prim_r = torch.cat([postures, geometries_r_selected, existence], dim=-1)

        # Point labels
        label_point_instance = assigns_instance.argmax(dim=1)
        label_point_semantic = assigns_semantic.argmax(dim=1)

        # Prim labels
        label_prim_instance = torch.arange(self.hparams.n_prim, device=device).expand(bn, -1)
        label_prim_semantic = weights_attn.argmax(dim=1)

        for i in range(bn):
            save_results(
                save_path=save_path[i], id=id[i], n_prim=self.hparams.n_prim,
                n_semantic=self.hparams.n_semantic, prim_type=self.prim_type,
                point_instance=[xyz_input[i], label_point_instance[i]],
                point_semantic=[xyz_input[i], label_point_semantic[i]],
                mesh_instance=[vectors_prim_i[i], label_prim_instance[i]],
                mesh_semantic=[vectors_prim_i[i], label_prim_semantic[i]],
                mesh_repeat=[vectors_prim_r[i], label_prim_semantic[i]],
            )
