from torch.utils.data import DataLoader
from lightning import LightningDataModule
from data.ShapeNetNormal import ShapeNetNormal, ShapeNetNormalVal


class PCDataModule(LightningDataModule):
    def __init__(self, args):
        super(PCDataModule, self).__init__()

        self.save_hyperparameters(args)
        self.prepare_data_per_node = False
        self.allow_zero_length_dataloader_with_multiple_devices = False
        self._log_hyperparams = False

    def setup(self, stage=None):
        self.train_dataset = ShapeNetNormal(
            root=self.hparams.data_dir, npoints=self.hparams.n_point, split='train',
            class_choice=[i.lower() for i in self.hparams.class_choice]
        )
        self.test_dataset = ShapeNetNormal(
            root=self.hparams.data_dir, npoints=self.hparams.n_point, split='test',
            class_choice=[i.lower() for i in self.hparams.class_choice]
        )
        self.val_dataset = ShapeNetNormalVal(classes=self.hparams.class_choice, npoints=self.hparams.n_point)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_dataset.__len__(),
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            persistent_workers=True,
        )
