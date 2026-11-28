import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data_pipeline.patch_dataset import SARPatchDataset
from src.data_pipeline.scene_balanced_sampler import SceneBalancedSampler
from src.data_pipeline.scene_local_batch_sampler import SceneLocalBatchSampler
from src.data_pipeline.losses import MaskedBCEDiceLoss
from src.models.unet import UNet


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "training"


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

CONFIG = {
    "seed": 42,
    "epochs": 30,
    "epoch_size": 44005,
    "batch_size": 8,
    "validation_batch_size": 8,
    "scene_cache_size": 2,
    "num_workers": 0,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "gradient_clip": 1.0,
    "base_channels": 32,
    "input_channels": 2,
    "output_channels": 1,
    "threshold": 0.5,
    "scheduler_factor": 0.5,
    "scheduler_patience": 3,
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("CUDA GPU detected:", torch.cuda.get_device_name(0))

    else:

        device = torch.device("cpu")

        print("CUDA unavailable. Using CPU.")

    return device


# ============================================================
# DATASET AND DATALOADERS
# ============================================================

def create_dataloaders():

    print("\nINITIALIZING DATASETS")

    train_dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=CONFIG["scene_cache_size"],
    )

    validation_dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="validation",
        cache_size=CONFIG["scene_cache_size"],
    )

    print("\nTRAIN DATASET:", len(train_dataset))
    print("VALIDATION DATASET:", len(validation_dataset))

    # --------------------------------------------------------
    # Training sampler
    # --------------------------------------------------------

    base_sampler = SceneBalancedSampler(
        dataset=train_dataset,
        epoch_size=CONFIG["epoch_size"],
        seed=CONFIG["seed"],
    )

    batch_sampler = SceneLocalBatchSampler(
        dataset=train_dataset,
        sampler=base_sampler,
        batch_size=CONFIG["batch_size"],
        seed=CONFIG["seed"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    # --------------------------------------------------------
    # Validation remains naturally distributed.
    # No balancing or oversampling.
    # --------------------------------------------------------

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=CONFIG["validation_batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, validation_loader, batch_sampler


# ============================================================
# SEGMENTATION METRICS
# ============================================================

class SegmentationMetrics:

    def __init__(self):

        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

        self.valid_pixels = 0

    @torch.no_grad()
    def update(self, logits, targets, valid_mask):

        # Convert configured probability threshold to logit threshold.
        threshold = CONFIG["threshold"]

        if not 0.0 < threshold < 1.0:
            raise ValueError("Threshold must be between 0 and 1.")

        logit_threshold = np.log(
            threshold / (1.0 - threshold)
        )

        predictions = logits >= logit_threshold

        targets = targets >= 0.5

        valid = valid_mask.bool()

        predictions = predictions & valid
        targets = targets & valid

        self.tp += (predictions & targets).sum().item()

        self.fp += (
            predictions & ~targets & valid
        ).sum().item()

        self.fn += (
            ~predictions & targets & valid
        ).sum().item()

        self.tn += (
            ~predictions & ~targets & valid
        ).sum().item()

        self.valid_pixels += valid.sum().item()

    def compute(self):

        epsilon = 1e-8

        dice = (
            2 * self.tp
            / (2 * self.tp + self.fp + self.fn + epsilon)
        )

        iou = (
            self.tp
            / (self.tp + self.fp + self.fn + epsilon)
        )

        precision = (
            self.tp
            / (self.tp + self.fp + epsilon)
        )

        recall = (
            self.tp
            / (self.tp + self.fn + epsilon)
        )

        return {
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "valid_pixels": self.valid_pixels,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
        }


# ============================================================
# TRAINING ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_function,
    device,
    epoch,
    dry_run=False,
):

    model.train()

    total_loss = 0.0
    total_batches = 0

    metrics = SegmentationMetrics()

    start_time = time.perf_counter()

    for batch_index, batch in enumerate(loader):

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        valid_masks = batch["valid_mask"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = loss_function(
            logits,
            masks,
            valid_masks,
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Non-finite training loss at epoch {epoch}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            CONFIG["gradient_clip"],
        )

        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

        metrics.update(
            logits.detach(),
            masks,
            valid_masks,
        )

        if batch_index % 25 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Batch {batch_index + 1}/{len(loader)} | "
                f"Loss {loss.item():.5f}"
            )

        if dry_run:
            break

    elapsed = time.perf_counter() - start_time

    if total_batches == 0:
        raise RuntimeError("No training batches processed.")

    result = metrics.compute()

    result["loss"] = total_loss / total_batches
    result["batches"] = total_batches
    result["seconds"] = elapsed

    return result


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    loss_function,
    device,
    dry_run=False,
):

    model.eval()

    total_loss = 0.0
    total_batches = 0

    metrics = SegmentationMetrics()

    start_time = time.perf_counter()

    for batch_index, batch in enumerate(loader):

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True,
        )

        valid_masks = batch["valid_mask"].to(
            device,
            non_blocking=True,
        )

        logits = model(images)

        loss = loss_function(
            logits,
            masks,
            valid_masks,
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss.")

        total_loss += loss.item()
        total_batches += 1

        metrics.update(
            logits,
            masks,
            valid_masks,
        )

        if dry_run:
            break

    if total_batches == 0:
        raise RuntimeError("No validation batches processed.")

    result = metrics.compute()

    result["loss"] = total_loss / total_batches
    result["batches"] = total_batches
    result["seconds"] = time.perf_counter() - start_time

    return result


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_dice,
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_dice": best_dice,

        "config": CONFIG,
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    device,
):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_dice = checkpoint["best_dice"]

    print("\nCHECKPOINT RESTORED")

    print("Starting epoch:", start_epoch)

    print("Previous best Dice:", best_dice)

    return start_epoch, best_dice


# ============================================================
# CSV LOGGING
# ============================================================

def initialize_log(path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not path.exists():

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "epoch",
                "train_loss",
                "train_dice",
                "train_iou",
                "train_precision",
                "train_recall",
                "validation_loss",
                "validation_dice",
                "validation_iou",
                "validation_precision",
                "validation_recall",
                "learning_rate",
                "train_seconds",
                "validation_seconds",
            ])


def append_log(
    path,
    epoch,
    train,
    validation,
    optimizer,
):

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            epoch,
            train["loss"],
            train["dice"],
            train["iou"],
            train["precision"],
            train["recall"],
            validation["loss"],
            validation["dice"],
            validation["iou"],
            validation["precision"],
            validation["recall"],
            optimizer.param_groups[0]["lr"],
            train["seconds"],
            validation["seconds"],
        ])


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run one training batch and one validation batch.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    set_seed(CONFIG["seed"])

    device = get_device()

    # --------------------------------------------------------
    # Run directory
    # --------------------------------------------------------

    run_name = (
        "dry_run"
        if args.dry_run
        else "baseline_unet"
    )

    run_dir = RESULTS_DIR / run_name

    checkpoint_dir = run_dir / "checkpoints"

    log_dir = run_dir / "logs"

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = log_dir / "training_log.csv"

    initialize_log(log_path)

    config_path = run_dir / "config.json"

    with config_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                **CONFIG,
                "device": str(device),
                "dry_run": args.dry_run,
            },
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Dataloaders
    # --------------------------------------------------------

    train_loader, validation_loader, batch_sampler = (
        create_dataloaders()
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = UNet(
        in_channels=CONFIG["input_channels"],
        out_channels=CONFIG["output_channels"],
        base_channels=CONFIG["base_channels"],
    ).to(device)

    print("\nMODEL PARAMETERS:")

    print(
        sum(p.numel() for p in model.parameters())
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    loss_function = MaskedBCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5,
        smooth=1.0,
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=CONFIG["scheduler_factor"],
        patience=CONFIG["scheduler_patience"],
    )

    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    start_epoch = 1

    best_dice = float("-inf")

    if args.resume:

        start_epoch, best_dice = load_checkpoint(
            Path(args.resume),
            model,
            optimizer,
            scheduler,
            device,
        )

    # --------------------------------------------------------
    # Epoch count
    # --------------------------------------------------------

    epochs = (
        1
        if args.dry_run
        else args.epochs or CONFIG["epochs"]
    )

    print("\n" + "=" * 65)

    print("TRAINING STARTED")

    print("Device:", device)

    print("Epochs:", epochs)

    print("Dry run:", args.dry_run)

    print("=" * 65)

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(start_epoch, epochs + 1):

        print(f"\n{'=' * 65}")

        print(f"EPOCH {epoch}/{epochs}")

        print(f"{'=' * 65}")

        batch_sampler.set_epoch(epoch - 1)

        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            device,
            epoch,
            dry_run=args.dry_run,
        )

        validation_result = validate(
            model,
            validation_loader,
            loss_function,
            device,
            dry_run=args.dry_run,
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        if not args.dry_run:

            scheduler.step(
                validation_result["dice"]
            )

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print("\nTRAIN RESULTS")

        print(f"Loss      : {train_result['loss']:.6f}")

        print(f"Dice      : {train_result['dice']:.6f}")

        print(f"IoU       : {train_result['iou']:.6f}")

        print(f"Precision : {train_result['precision']:.6f}")

        print(f"Recall    : {train_result['recall']:.6f}")

        print("\nVALIDATION RESULTS")

        print(f"Loss      : {validation_result['loss']:.6f}")

        print(f"Dice      : {validation_result['dice']:.6f}")

        print(f"IoU       : {validation_result['iou']:.6f}")

        print(f"Precision : {validation_result['precision']:.6f}")

        print(f"Recall    : {validation_result['recall']:.6f}")

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        append_log(
            log_path,
            epoch,
            train_result,
            validation_result,
            optimizer,
        )

        # ----------------------------------------------------
        # Save best checkpoint FIRST
        # ----------------------------------------------------

        best_checkpoint_path = (
            checkpoint_dir / "best_checkpoint.pth"
        )

        validation_dice = validation_result["dice"]

        # Always create the first best checkpoint.
        # This also handles an existing run whose best
        # checkpoint file is missing.
        is_best = (
            not best_checkpoint_path.exists()
            or validation_dice > best_dice
        )

        if is_best:

            best_dice = validation_dice

            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_dice,
            )

            print(
                "\nNew best validation Dice:",
                best_dice,
            )

        # ----------------------------------------------------
        # Save last checkpoint AFTER updating best Dice
        # ----------------------------------------------------

        save_checkpoint(
            checkpoint_dir / "last_checkpoint.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best_dice,
        )

        if args.dry_run:
            break

    print("\nTRAINING PIPELINE FINISHED")

    print("Run directory:", run_dir)

    print("CSV log:", log_path)

    print("Best Dice:", best_dice)


if __name__ == "__main__":
    main()