import os
import torch
from models.AISSR_PL import AISSR_PL
from data.DataModule import PCDataModule
from utils.FileRW import check_and_create_dirs
from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint, progress, LearningRateMonitor

torch.set_float32_matmul_precision('highest')

def train_predict(args):
    print("save path:", f'\033[0;31;40m{args.save_dir}\033[0m')

    checkpoint_save_dir = str(os.path.join(args.save_dir, 'checkpoint'))
    process_save_dir = str(os.path.join(args.save_dir, 'process'))
    final_save_dir = str(os.path.join(args.save_dir, 'final'))
    check_and_create_dirs([checkpoint_save_dir, process_save_dir, final_save_dir])

    max_epochs = args.cube_epochs + args.sq_epochs + args.dsq_epochs

    logger = TensorBoardLogger(save_dir=str(args.save_dir), name="logger")
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    bar = progress.TQDMProgressBar(refresh_rate=5)
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_save_dir, filename="checkpoint" + '-{epoch:04d}',
        every_n_epochs=args.checkpoint_epochs, save_top_k=-1,
    )

    trainer = Trainer(
        devices=[args.devices], max_epochs=max_epochs,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        logger=logger, callbacks=[checkpoint_callback, lr_monitor, bar],
    )

    dataset = PCDataModule(args)

    if args.resume_from_checkpoint is not None:
        map_location = torch.device(f'cuda:{args.devices}')
        model = AISSR_PL.load_from_checkpoint(
            checkpoint_path=args.resume_from_checkpoint, map_location=map_location, strict=False, args=args
        )
    else:
        model = AISSR_PL(args=args)

    trainer.fit(model, dataset, ckpt_path=args.resume_from_checkpoint)
    trainer.predict(model, dataset)


if __name__ == '__main__':
    from args import get_args

    args = get_args()
    train_predict(args)