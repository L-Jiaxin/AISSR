import argparse


def get_args(parser=argparse.ArgumentParser(conflict_handler='resolve')):
    model_group = parser.add_argument_group(title='model options')
    data_group = parser.add_argument_group(title='data options')
    train_group = parser.add_argument_group(title='train options')
    output_group = parser.add_argument_group(title='output options')

    model_group.add_argument("--n_prim", type=int, default=16, help="primitive number")
    model_group.add_argument("--n_semantic", type=int, default=6, help="semantic number")
    model_group.add_argument("--n_sample", type=int, default=256, help="sampled point number of each primitive")
    model_group.add_argument("--d_point", type=int, default=384,
                             help="dimension of point-wise features output by the encoder,"
                                  "equal to the sum of the geometry and posture feature dimensions.")
    model_group.add_argument("--b_sparse", type=bool, default=True, help="use sparsemax or softmax")
    model_group.add_argument("--b_adaptive_T", type=bool, default=True, help="use adaptive temperature")
    model_group.add_argument("--n_exist_low_bound", type=int, default=20,
                             help="existence probability of primitives related")

    data_group.add_argument("--data_dir", type=str, help="dataset root path")
    data_group.add_argument("--n_point", type=int, default=2048, help="point number of input point cloud")
    data_group.add_argument("--class_choice", default=['airplane', 'chair', 'table', 'animal'], help="categories")

    train_group.add_argument("--devices", type=int, default=0)
    train_group.add_argument("--batch_size", type=int, default=112)
    train_group.add_argument("--lr", type=float, default=0.001)
    train_group.add_argument("--eta_min", type=float, default=0.0002)
    train_group.add_argument("--weight_decay", type=float, default=0.001)
    train_group.add_argument("--num_workers", type=int, default=16)
    train_group.add_argument("--pin_memory", type=bool, default=True)
    train_group.add_argument("--w", default={"hd": 1, "rec": 1, "wd": [0.3, 0.6], "c": [0.1, 0.3], "a": 0.1},
                             help="weights for loss")
    train_group.add_argument("--gradient_clip_algorithm", type=str, default="norm")
    train_group.add_argument("--gradient_clip_val", type=float, default=1.0)
    train_group.add_argument("--hd_epochs", type=int, default=50)
    train_group.add_argument("--cube_epochs", type=int, default=100)
    train_group.add_argument("--sq_epochs", type=int, default=100)
    train_group.add_argument("--dsq_epochs", type=int, default=300)
    train_group.add_argument("--resume_from_checkpoint", type=str, help="checkpoint dir")

    output_group.add_argument("--log_every_n_steps", type=int, default=10, help="logger frequency")
    output_group.add_argument("--checkpoint_epochs", type=int, default=10, help="checkpoint frequency")
    output_group.add_argument("--check_val_every_n_epoch", type=int, default=10, help="checkpoint")
    output_group.add_argument("--save_dir", type=str, default="./results", help="result dir")
    output_group.add_argument("--trained_model_dir", type=str, default="./trained/ShapeNetNormal4096.pth")

    args = parser.parse_args()

    return args
