
import os
import time
import torch
from torch.utils.tensorboard import SummaryWriter


class Trainer:
    def __init__(
        self,
        max_epochs,
        device,
        log_dir,
        checkpoint_path,
        patience=None
    ):
        self.max_epochs = max_epochs
        self.device = device
        self.log_dir = log_dir
        self.checkpoint_path = checkpoint_path
        self.patience = patience


    def fit_epoch(self, train_loader):
        self.model.train()

        total_loss = 0
        correct = 0
        seen = 0

        for x, y in train_loader:
            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(x)
            loss = self.model.loss(outputs, y)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            seen += x.size(0)

        return total_loss / seen, correct / seen


    def evaluate(self, val_loader):
        self.model.eval()

        total_loss = 0
        correct = 0
        seen = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device)

                outputs = self.model(x)
                loss = self.model.loss(outputs, y)

                total_loss += loss.item() * x.size(0)
                correct += (outputs.argmax(dim=1) == y).sum().item()
                seen += x.size(0)

        return total_loss / seen, correct / seen


    def predict(self, data_loader):
        self.model.eval()

        all_probs = []
        all_labels = []

        with torch.no_grad():
            for x, y in data_loader:
                x = x.to(self.device)

                outputs = self.model(x)
                probs = torch.softmax(outputs, dim=1)

                all_probs.append(probs.cpu())
                all_labels.append(y.cpu())

        return torch.cat(all_probs), torch.cat(all_labels)


    def fit(self, model, data):
        os.makedirs(
            os.path.dirname(self.checkpoint_path),
            exist_ok=True
        )

        self.model = model.to(self.device)
        self.optimizer = self.model.configure_optimizers()

        writer = SummaryWriter(self.log_dir)

        best_acc = float('-inf')
        best_epoch = 0

        total_time = 0
        val_acc_history = []

        epochs_without_improvement = 0
        stopped_epoch = self.max_epochs

        for epoch in range(self.max_epochs):

            start = time.time()

            train_loss, train_acc = self.fit_epoch(
                data.train_dataloader()
            )

            val_loss, val_acc = self.evaluate(
                data.val_dataloader()
            )

            val_acc_history.append(val_acc)

            epoch_time = time.time() - start
            total_time += epoch_time

            writer.add_scalar(
                'Loss/train',
                train_loss,
                epoch
            )

            writer.add_scalar(
                'Loss/validation',
                val_loss,
                epoch
            )

            writer.add_scalar(
                'Acc/train',
                train_acc,
                epoch
            )

            writer.add_scalar(
                'Acc/validation',
                val_acc,
                epoch
            )

            # Save a checkpoint whenever validation accuracy improves
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch + 1

                torch.save(
                    self.model.state_dict(),
                    self.checkpoint_path
                )

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1


            print(
                f"Epoch {epoch + 1}/{self.max_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Time: {epoch_time:.2f}s"
            )


            # Stop if validation accuracy has not improved
            # for the specified number of consecutive epochs
            if (
                self.patience is not None
                and epochs_without_improvement >= self.patience
            ):
                stopped_epoch = epoch + 1

                print(
                    f"\nEarly stopping triggered at "
                    f"epoch {stopped_epoch}."
                )

                break


        writer.close()

        print(
            f"\nTotal training time: "
            f"{total_time:.2f}s"
        )

        print(
            f"Best validation accuracy: "
            f"{best_acc:.4f}"
        )

        print(
            f"Best epoch: {best_epoch}"
        )

        print(
            f"Training stopped at epoch: "
            f"{stopped_epoch}"
        )


        # Restore the weights from the best validation epoch
        self.model.load_state_dict(
            torch.load(
                self.checkpoint_path,
                map_location=self.device
            )
        )

        print(
            f"Best checkpoint restored from "
            f"epoch {best_epoch}."
        )


        return (
            best_acc,
            total_time,
            val_acc_history,
            stopped_epoch,
            best_epoch
        )
