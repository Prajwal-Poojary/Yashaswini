import matplotlib.pyplot as plt
import numpy as np
import torch
import os

def plot_signals(real_signals, fake_signals, epoch, save_dir='training_checkpoints'):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # signals shape: (batch, 1, 1024)
    real = real_signals[0, 0, :].detach().cpu().numpy()
    fake = fake_signals[0, 0, :].detach().cpu().numpy()

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(real)
    plt.title("Real Signal Sample")
    plt.ylim(-1.5, 1.5)

    plt.subplot(1, 2, 2)
    plt.plot(fake)
    plt.title("Fake Signal Sample")
    plt.ylim(-1.5, 1.5)
    
    plt.suptitle(f"Epoch {epoch}")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/epoch_{epoch}.png")
    plt.close()

def plot_loss(g_losses, c_losses, save_dir='training_checkpoints'):
    plt.figure(figsize=(10, 5))
    plt.plot(g_losses, label="Generator Loss")
    plt.plot(c_losses, label="Critic Loss")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(f"{save_dir}/loss_curve.png")
    plt.close()
