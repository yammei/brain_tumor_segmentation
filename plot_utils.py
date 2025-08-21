import os
import matplotlib.pyplot as plt

def plot_history(history, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    # history: {"epoch": [...], "train_loss": [...], "ap50": [...], "prec05": [...], "rec05": [...]}
    epochs = history.get("epoch", [])
    if not epochs:
        return
    # 1) Loss
    plt.figure()
    plt.plot(epochs, history.get("train_loss", []), marker="o")
    plt.xlabel("Epoch"); plt.ylabel("Train Loss"); plt.title("Training Loss")
    plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()

    # 2) AP/PR
    plt.figure()
    if "ap50" in history:
        plt.plot(epochs, history["ap50"], marker="o", label="AP@0.5")
    if "prec05" in history:
        plt.plot(epochs, history["prec05"], marker="o", label="Precision@0.5")
    if "rec05" in history:
        plt.plot(epochs, history["rec05"], marker="o", label="Recall@0.5")
    plt.xlabel("Epoch"); plt.ylabel("Metric")
    plt.title("Validation Metrics")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "val_metrics.png"))
    plt.close()
