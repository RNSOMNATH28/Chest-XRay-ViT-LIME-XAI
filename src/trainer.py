import os
import torch
from tqdm import tqdm


class EarlyStopping:

    def __init__(self, patience=5, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0

    def step(self, val_loss):

        if self.best_loss is None:
            self.best_loss = val_loss
            return False

        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return False

        self.counter += 1

        if self.counter >= self.patience:
            return True

        return False


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress_bar:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    epoch_loss = total_loss / len(loader)

    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def validate_one_epoch(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    epoch_loss = total_loss / len(loader)

    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    device,
    epochs,
    patience,
    model_name,
    checkpoint_path
):

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": []
    }

    # ==========================================
    # CHECKPOINT DIRECTORY
    # ==========================================

    checkpoint_dir = os.path.dirname(
        checkpoint_path
    )

    os.makedirs(
        checkpoint_dir,
        exist_ok=True
    )

    # ==========================================
    # RESUME FROM LAST CHECKPOINT
    # ==========================================

    last_checkpoint_path = os.path.join(
        checkpoint_dir,
        f"{model_name}_last.pth"
    )

    start_epoch = 0

    best_val_accuracy = 0.0

    if os.path.exists(last_checkpoint_path):

        print(
            "\n✓ Found checkpoint:"
        )

        print(
            last_checkpoint_path
        )

        checkpoint = torch.load(
            last_checkpoint_path,
            map_location=device
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if "scheduler_state_dict" in checkpoint:

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        start_epoch = checkpoint.get(
            "epoch",
            0
        )

        best_val_accuracy = checkpoint.get(
            "best_val_accuracy",
            0.0
        )

        history = checkpoint.get(
            "history",
            history
        )

        print(
            f"\n✓ Resuming "
            f"{model_name.upper()} "
            f"from Epoch "
            f"{start_epoch + 1}/{epochs}"
        )

    else:

        print(
            f"\nStarting "
            f"{model_name.upper()} "
            f"from Epoch 1/{epochs}"
        )

    # ==========================================
    # EARLY STOPPING
    # ==========================================

    early_stopping = EarlyStopping(
        patience=patience
    )

    # ==========================================
    # TRAINING LOOP
    # ==========================================

    for epoch in range(
        start_epoch,
        epochs
    ):

        print(
            f"\n{'=' * 50}"
        )

        print(
            f"{model_name.upper()} "
            f"Epoch {epoch + 1}/{epochs}"
        )

        # ======================================
        # TRAIN
        # ======================================

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # ======================================
        # VALIDATION
        # ======================================

        val_loss, val_accuracy = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        scheduler.step(
            val_loss
        )

        # ======================================
        # HISTORY
        # ======================================

        history["train_loss"].append(
            float(train_loss)
        )

        history["train_accuracy"].append(
            float(train_accuracy)
        )

        history["val_loss"].append(
            float(val_loss)
        )

        history["val_accuracy"].append(
            float(val_accuracy)
        )

        history["learning_rate"].append(
            float(current_lr)
        )

        # ======================================
        # PRINT RESULTS
        # ======================================

        print(
            f"Train Loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Train Accuracy: "
            f"{train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: "
            f"{val_loss:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{val_accuracy:.4f}"
        )

        # ======================================
        # UPDATE BEST MODEL
        # ======================================

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            best_model_data = {

                "epoch": epoch + 1,

                "model_name": model_name,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scheduler_state_dict":
                    scheduler.state_dict(),

                "val_accuracy":
                    val_accuracy,

                "best_val_accuracy":
                    best_val_accuracy,

                "history":
                    history
            }

            torch.save(
                best_model_data,
                checkpoint_path
            )

            print(
                "✓ New best model saved"
            )

        # ======================================
        # SAVE EVERY EPOCH
        # ======================================

        epoch_checkpoint_path = os.path.join(
            checkpoint_dir,
            f"{model_name}_epoch_{epoch + 1:02d}.pth"
        )

        checkpoint_data = {

            "epoch": epoch + 1,

            "model_name": model_name,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "train_loss":
                train_loss,

            "train_accuracy":
                train_accuracy,

            "val_loss":
                val_loss,

            "val_accuracy":
                val_accuracy,

            "best_val_accuracy":
                best_val_accuracy,

            "history":
                history
        }

        torch.save(
            checkpoint_data,
            epoch_checkpoint_path
        )

        print(
            f"✓ Epoch checkpoint saved: "
            f"{epoch_checkpoint_path}"
        )

        # ======================================
        # SAVE LAST CHECKPOINT
        # ======================================

        torch.save(
            checkpoint_data,
            last_checkpoint_path
        )

        print(
            f"✓ Last checkpoint updated"
        )

        # ======================================
        # EARLY STOPPING
        # ======================================

        if early_stopping.step(
            val_loss
        ):

            print(
                "\nEarly stopping activated."
            )

            break

    return history