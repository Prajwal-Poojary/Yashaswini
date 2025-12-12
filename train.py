import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from models import Generator, Critic
from dataset import VibrationDataset
from utils import plot_signals, plot_loss
import numpy as np

# Prams
NOISE_DIM = 256
BATCH_SIZE = 64
LR = 1e-4
EPOCHS = 40 # Short training for demo
CRITIC_ITERATIONS = 5
LAMBDA_GP = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def gradient_penalty(critic, real, fake, device):
    BATCH_SIZE, C, L = real.shape
    epsilon = torch.rand((BATCH_SIZE, 1, 1)).to(device)
    epsilon = epsilon.repeat(1, C, L)
    
    interpolated_images = real * epsilon + fake * (1 - epsilon)
    interpolated_images.requires_grad_(True)

    # Calculate critic scores
    mixed_scores = critic(interpolated_images)

    # Take the gradient of the scores with respect to the images
    gradient = torch.autograd.grad(
        inputs=interpolated_images,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
    )[0]
    
    gradient = gradient.view(gradient.shape[0], -1)
    gradient_norm = gradient.norm(2, dim=1)
    gradient_penalty = torch.mean((gradient_norm - 1) ** 2)
    return gradient_penalty

def train():
    print(f"Starting training on {DEVICE}...")
    
    dataset = VibrationDataset()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    gen = Generator(NOISE_DIM).to(DEVICE)
    critic = Critic().to(DEVICE)
    
    opt_gen = optim.Adam(gen.parameters(), lr=LR, betas=(0.0, 0.9))
    opt_critic = optim.Adam(critic.parameters(), lr=LR, betas=(0.0, 0.9))
    
    c_losses = []
    g_losses = []
    
    for epoch in range(EPOCHS):
        for batch_idx, real in enumerate(loader):
            real = real.to(DEVICE)
            
            # --- Train Critic ---
            for _ in range(CRITIC_ITERATIONS):
                noise = torch.randn(BATCH_SIZE, NOISE_DIM).to(DEVICE)
                fake = gen(noise)
                
                critic_real = critic(real)
                critic_fake = critic(fake)
                
                gp = gradient_penalty(critic, real, fake, DEVICE)
                
                # WGAN Loss: maximize E[critic(real)] - E[critic(fake)]
                # i.e. minimize -(E[critic(real)] - E[critic(fake)])
                loss_critic = -(torch.mean(critic_real) - torch.mean(critic_fake)) + LAMBDA_GP * gp
                
                opt_critic.zero_grad()
                loss_critic.backward(retain_graph=True)
                opt_critic.step()
            
            # --- Train Generator ---
            # maximize E[critic(fake)] <-> minimize -E[critic(fake)]
            loss_gen = -torch.mean(critic(fake))
            
            opt_gen.zero_grad()
            loss_gen.backward()
            opt_gen.step()
            
            if batch_idx % 10 == 0:
                c_losses.append(loss_critic.item())
                g_losses.append(loss_gen.item())
        
        print(f"Epoch [{epoch}/{EPOCHS}] Loss C: {loss_critic.item():.4f}, Loss G: {loss_gen.item():.4f}")
        
        # Visualize
        with torch.no_grad():
            fake_display = gen(torch.randn(1, NOISE_DIM).to(DEVICE))
            plot_signals(real, fake_display, epoch)

    plot_loss(g_losses, c_losses)
    
    # Save model
    torch.save(gen.state_dict(), "generator.pth")
    print("Training finished. Generator saved.")

if __name__ == "__main__":
    train()
