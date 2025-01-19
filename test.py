import torch
from models.AISSR_PL import AISSR_PL
from data.DataModule import PCDataModule
from lightning import Trainer

torch.set_float32_matmul_precision('highest')


def test_predict(args):
    print("save path:", f'\033[0;31;40m{args.save_dir}\033[0m')

    max_epochs = args.cube_epochs + args.sq_epochs + args.dsq_epochs

    trainer = Trainer(devices="auto", max_epochs=max_epochs)
    model = AISSR_PL(args=args)
    model.load_state_dict(
        torch.load(
            args.trained_model_dir, map_location=torch.device('cuda:0'), weights_only=True
        )
    )
    model.prim_type = 'dsq'

    dataset = PCDataModule(args)
    trainer.predict(model, dataset)


if __name__ == '__main__':
    from args import get_args

    args = get_args()
    test_predict(args)
