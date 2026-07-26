"""Train the SRNR model on paired 3D MRI volumes."""

import argparse
import glob
import os
import random

import nibabel as nb
import numpy as np
import scipy.io as sio


def parse_args():
    parser = argparse.ArgumentParser(description="Train the SRNR 3D MRI model.")
    parser.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)),
                        help="Repository root (default: directory containing this script).")
    parser.add_argument("--gpu", type=int, default=None,
                        help="GPU index to expose. Omit to respect CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=96)
    parser.add_argument("--filters", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--max-subjects", type=int, default=None,
                        help="Limit subjects for a smoke test.")
    parser.add_argument("--max-blocks", type=int, default=None,
                        help="Limit extracted blocks for a smoke test.")
    parser.add_argument("--model-dir", default=None,
                        help="Checkpoint directory (default: <root>/srnoise).")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--no-summary", action="store_true")
    return parser.parse_args()


def configure_gpu(gpu_index):
    if gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")


def require_matching_volume(path, expected_shape, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {label}: {path}")
    image = nb.load(path)
    if image.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for {label}: expected {expected_shape}, got {image.shape} ({path})"
        )
    return image.get_fdata(dtype=np.float32)


def main():
    args = parse_args()
    configure_gpu(args.gpu)

    import tensorflow as tf
    from tensorflow.keras.callbacks import LearningRateScheduler, ModelCheckpoint
    from tensorflow.keras.optimizers import Adam

    import utils
    from munet import munet_3d_model

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.block_size < 1:
        raise ValueError("--block-size must be at least 1")
    if not 0 <= args.validation_split < 1:
        raise ValueError("--validation-split must be in [0, 1)")

    root = os.path.abspath(args.root)
    noise_sigma = args.noise_sigma
    model_dir = os.path.abspath(args.model_dir) if args.model_dir else os.path.join(root, "srnoise")

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    tf.keras.backend.clear_session()

    physical_gpus = tf.config.list_physical_devices("GPU")
    for gpu in physical_gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"TensorFlow {tf.__version__}; visible GPUs: {len(physical_gpus)}")

    data_dir = os.path.join(root, "data_noise", "train")
    files = sorted(glob.glob(os.path.join(data_dir, f"sub-*_brain_{noise_sigma:.1f}.nii.gz")))
    if args.max_subjects is not None:
        files = files[:args.max_subjects]

    print(f"========== Training Sigma = {noise_sigma:.1f} ==========")
    print(f"Repository root: {root}")
    print(f"Found {len(files)} training samples.")
    if not files:
        raise FileNotFoundError(f"No matching training files found in {data_dir}")

    input_blocks = []
    target_blocks = []
    mask_blocks = []

    for index, noisy_path in enumerate(files, start=1):
        filename = os.path.basename(noisy_path)
        subject = filename.split(f"_brain_{noise_sigma:.1f}.nii.gz")[0]
        print(f"  [{index}/{len(files)}] Extracting blocks for: {subject}")

        noisy_image = nb.load(noisy_path)
        noisy = noisy_image.get_fdata(dtype=np.float32)
        shape = noisy_image.shape
        mask_path = os.path.join(root, "data", "train", f"{subject}_brain_mask.nii.gz")
        upsampled_path = os.path.join(root, "data_ups", "train", f"{subject}_brain_ups.nii.gz")
        mask = require_matching_volume(mask_path, shape, "brain mask").astype(bool)
        upsampled = require_matching_volume(upsampled_path, shape, "upsampled input")

        noisy = noisy[..., np.newaxis]
        upsampled = upsampled[..., np.newaxis]
        mask = mask[..., np.newaxis]

        normalized_input, normalized_target = utils.normalize_image(upsampled, noisy, mask)
        block_indices, _ = utils.block_ind(mask, sz_block=args.block_size)
        input_blocks.append(utils.extract_block(normalized_input, block_indices))
        target_blocks.append(utils.extract_block(normalized_target, block_indices))
        mask_blocks.append(utils.extract_block(mask, block_indices))

    all_inputs = np.concatenate(input_blocks, axis=0).astype(np.float32, copy=False)
    all_targets = np.concatenate(target_blocks, axis=0).astype(np.float32, copy=False)
    all_masks = np.concatenate(mask_blocks, axis=0).astype(np.float32, copy=False)

    if args.max_blocks is not None:
        all_inputs = all_inputs[:args.max_blocks]
        all_targets = all_targets[:args.max_blocks]
        all_masks = all_masks[:args.max_blocks]

    block_count = all_inputs.shape[0]
    if block_count < 1:
        raise ValueError("No training blocks were extracted")
    if args.validation_split > 0 and block_count < 2:
        raise ValueError("At least two blocks are required when validation is enabled")
    print(f"Loaded {block_count} blocks with shape {all_inputs.shape[1:4]}.")

    residual_targets = all_targets - all_inputs
    residual_targets = np.concatenate((residual_targets, all_masks), axis=-1)

    model = munet_3d_model(1, 1, filter_num=args.filters)
    if not args.no_summary:
        model.summary()
    model.compile(
        loss=utils.mean_squared_error_weighted,
        optimizer=Adam(learning_rate=0.001),
    )

    def scheduler(epoch, _learning_rate):
        if epoch < 15:
            return 0.001
        if epoch < 35:
            return 0.0003
        return 0.0001

    os.makedirs(model_dir, exist_ok=True)
    checkpoint_name = f"srnoise_{noise_sigma:.1f}_ep{args.epochs}"
    checkpoint_path = os.path.join(model_dir, checkpoint_name + ".h5")
    monitor = "val_loss" if args.validation_split > 0 else "loss"
    callbacks = [
        LearningRateScheduler(scheduler, verbose=1),
        ModelCheckpoint(checkpoint_path, monitor=monitor, save_best_only=True),
    ]

    print(f"\n>>> Starting model training for Sigma={noise_sigma:.1f}...\n")
    history = model.fit(
        x=[all_inputs, all_masks],
        y=residual_targets,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    loss_path = os.path.join(model_dir, checkpoint_name + ".mat")
    sio.savemat(
        loss_path,
        {
            "loss_train": history.history["loss"],
            "loss_val": history.history.get("val_loss", []),
        },
    )
    print(f"Training completed. Checkpoint: {checkpoint_path}")
    print(f"Loss history: {loss_path}")


if __name__ == "__main__":
    main()
