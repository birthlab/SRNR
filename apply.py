"""Run SRNR inference on 3D MRI test volumes."""

import argparse
import glob
import lzma
import os
import shutil
import tempfile

import nibabel as nb
import numpy as np
from matplotlib import pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Apply a trained SRNR model.")
    parser.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)),
                        help="Repository root (default: directory containing this script).")
    parser.add_argument("--gpu", type=int, default=None,
                        help="GPU index to expose. Omit to respect CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--noise-sigma", type=float, default=0.4)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=96)
    parser.add_argument("--max-subjects", type=int, default=None,
                        help="Limit subjects for a smoke test.")
    parser.add_argument("--model-dir", default=None,
                        help="Checkpoint directory (default: <root>/srnoise).")
    parser.add_argument("--output-dir", default=None,
                        help="Prediction directory (default: <root>/pred/pred-srnoise-<sigma>).")
    return parser.parse_args()


def configure_gpu(gpu_index):
    if gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")


def load_matching_volume(path, expected_shape, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {label}: {path}")
    image = nb.load(path)
    if image.shape != expected_shape:
        raise ValueError(
            f"Shape mismatch for {label}: expected {expected_shape}, got {image.shape} ({path})"
        )
    return image.get_fdata(dtype=np.float32)


def prepare_checkpoint(checkpoint_path):
    """Return a loadable HDF5 path, expanding a lossless .xz archive if needed."""
    if os.path.exists(checkpoint_path):
        return checkpoint_path, None

    archive_path = checkpoint_path + ".xz"
    if not os.path.exists(archive_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path} or {archive_path}"
        )

    print(f"Decompressing checkpoint: {archive_path}")
    temporary_file = tempfile.NamedTemporaryFile(
        prefix="srnr_checkpoint_",
        suffix=".h5",
        delete=False,
    )
    temporary_path = temporary_file.name
    temporary_file.close()
    try:
        with lzma.open(archive_path, "rb") as source, open(temporary_path, "wb") as target:
            shutil.copyfileobj(source, target)
    except Exception:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise
    return temporary_path, temporary_path


def main():
    args = parse_args()
    configure_gpu(args.gpu)

    import tensorflow as tf
    from tensorflow.keras.models import load_model

    import utils

    root = os.path.abspath(args.root)
    noise_sigma = args.noise_sigma
    model_dir = os.path.abspath(args.model_dir) if args.model_dir else os.path.join(root, "srnoise")
    output_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else os.path.join(root, "pred", f"pred-srnoise-{noise_sigma:.1f}")
    )

    physical_gpus = tf.config.list_physical_devices("GPU")
    for gpu in physical_gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"TensorFlow {tf.__version__}; visible GPUs: {len(physical_gpus)}")
    print(f"\n========== Inference Sigma = {noise_sigma:.1f} ==========")

    checkpoint_name = f"srnoise_{noise_sigma:.1f}_ep{args.epoch}"
    checkpoint_path = os.path.join(model_dir, checkpoint_name + ".h5")
    checkpoint_path, temporary_checkpoint = prepare_checkpoint(checkpoint_path)
    try:
        print(f"Loading checkpoint: {checkpoint_path}")
        model = load_model(checkpoint_path, compile=False)
    finally:
        if temporary_checkpoint and os.path.exists(temporary_checkpoint):
            os.remove(temporary_checkpoint)

    noisy_dir = os.path.join(root, "data_noise", "test")
    upsampled_dir = os.path.join(root, "data_ups", "test")
    files = sorted(glob.glob(os.path.join(noisy_dir, f"sub-*_brain_{noise_sigma:.1f}.nii.gz")))
    if args.max_subjects is not None:
        files = files[:args.max_subjects]
    if not files:
        raise FileNotFoundError(f"No matching test files found in {noisy_dir}")
    print(f"Found {len(files)} test samples.")

    os.makedirs(output_dir, exist_ok=True)

    for index, noisy_path in enumerate(files, start=1):
        filename = os.path.basename(noisy_path)
        subject = filename.split(f"_brain_{noise_sigma:.1f}.nii.gz")[0]
        print(f"  [{index}/{len(files)}] Predicting: {subject}")

        noisy_image = nb.load(noisy_path)
        noisy = noisy_image.get_fdata(dtype=np.float32)
        shape = noisy_image.shape
        mask_path = os.path.join(root, "data", "test", f"{subject}_brain_mask.nii.gz")
        upsampled_path = os.path.join(upsampled_dir, f"{subject}_brain_ups.nii.gz")
        mask = load_matching_volume(mask_path, shape, "brain mask").astype(bool)
        upsampled = load_matching_volume(upsampled_path, shape, "upsampled input")

        upsampled = upsampled[..., np.newaxis]
        noisy = noisy[..., np.newaxis]
        mask = mask[..., np.newaxis]

        normalized_input, _ = utils.normalize_image(upsampled, upsampled, mask)
        normalized_noisy, _ = utils.normalize_image(noisy, noisy, mask)
        block_indices, _ = utils.block_ind(mask, sz_block=args.block_size)

        input_blocks = utils.extract_block(normalized_input, block_indices).astype(np.float32, copy=False)
        noisy_blocks = utils.extract_block(normalized_noisy, block_indices).astype(np.float32, copy=False)
        mask_blocks = utils.extract_block(mask, block_indices).astype(np.float32, copy=False)

        predicted_blocks = np.zeros_like(input_blocks, dtype=np.float32)
        for block_index in range(input_blocks.shape[0]):
            prediction = model.predict(
                [
                    input_blocks[block_index:block_index + 1],
                    mask_blocks[block_index:block_index + 1],
                ],
                verbose=0,
            )
            predicted_blocks[block_index:block_index + 1] = (
                prediction[..., 0:1] + input_blocks[block_index:block_index + 1]
            )
            print(f"    block {block_index + 1}/{input_blocks.shape[0]}", end="\r", flush=True)
        print()

        normalized_prediction, _ = utils.block2brain(predicted_blocks, block_indices, mask)
        prediction = utils.denormalize_image(upsampled, normalized_prediction, mask)

        prediction_path = os.path.join(output_dir, f"{subject}_srnoise_{noise_sigma:.1f}.nii.gz")
        output_image = nb.Nifti1Image(
            prediction.squeeze().astype(np.float32),
            noisy_image.affine,
            header=noisy_image.header.copy(),
        )
        nb.save(output_image, prediction_path)

        representative_block = input_blocks.shape[0] // 2
        slice_index = input_blocks.shape[2] // 2
        fig = plt.figure(figsize=(10, 10))
        panels = [
            (input_blocks[representative_block, :, slice_index, :, 0], "Input (Low-Res)"),
            (predicted_blocks[representative_block, :, slice_index, :, 0], "Prediction"),
            (noisy_blocks[representative_block, :, slice_index, :, 0], "Target (High-Res Noisy)"),
            (
                noisy_blocks[representative_block, :, slice_index, :, 0]
                - predicted_blocks[representative_block, :, slice_index, :, 0],
                "Target - Prediction",
            ),
        ]
        for panel_index, (image, title) in enumerate(panels, start=1):
            axis = fig.add_subplot(2, 2, panel_index)
            axis.imshow(image, clim=(-2, 2), cmap="gray")
            axis.set_title(title)
            axis.axis("off")
        fig.tight_layout()
        figure_path = os.path.join(output_dir, f"{subject}_srnoise_{noise_sigma:.1f}.png")
        fig.savefig(figure_path, dpi=150)
        plt.close(fig)
        print(f"    saved: {prediction_path}")
        print(f"    saved: {figure_path}")

    print("\nInference completed successfully!")


if __name__ == "__main__":
    main()
