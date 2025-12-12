import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, noise_dim=256, output_length=1024, channels=1):
        super(Generator, self).__init__()
        self.noise_dim = noise_dim
        self.output_length = output_length
        # We start from a smaller representation and upsample.
        # Target: 1024 length.
        # Let's say we start from length 16 and upsample by 4, 4, 4, -> 1024.
        # Or 16 -> 64 -> 256 -> 1024.
        # Input: (batch, noise_dim, 1) if we view noise as a 1D feature map of length 1, 
        # or just (batch, noise_dim) and project it.
        
        # Projection: noise_dim -> 512 * 16
        self.feature_map_size = 16
        self.base_channels = 512
        
        self.initial = nn.Linear(noise_dim, self.base_channels * self.feature_map_size)
        
        self.net = nn.Sequential(
            # Input: (batch, 512, 16)
            nn.ConvTranspose1d(512, 256, kernel_size=4, stride=4, padding=0), # 16 * 4 = 64
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            
            # Input: (batch, 256, 64)
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=4, padding=0), # 64 * 4 = 256
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            
            # Input: (batch, 128, 256)
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=4, padding=0), # 256 * 4 = 1024
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            
            # Input: (batch, 64, 1024) - final refinement
            nn.Conv1d(64, channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh() # Quantization usually -1 to 1 for signals
        )

    def forward(self, z):
        # z shape: (batch, noise_dim)
        x = self.initial(z)
        x = x.view(-1, self.base_channels, self.feature_map_size)
        return self.net(x)

class Critic(nn.Module):
    def __init__(self, input_length=1024, channels=1):
        super(Critic, self).__init__()
        # Input: (batch, 1, 1024)
        self.net = nn.Sequential(
            # Block 1: 1024 -> 256
            nn.Conv1d(channels, 64, kernel_size=4, stride=4, padding=0),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Block 2: 256 -> 64
            nn.Conv1d(64, 128, kernel_size=4, stride=4, padding=0),
            nn.LayerNorm([128, 64]), # WGAN-GP prefers LayerNorm or no norm over BatchNorm in Critic
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            
            # Block 3: 64 -> 16
            nn.Conv1d(128, 256, kernel_size=4, stride=4, padding=0),
            nn.LayerNorm([256, 16]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            
            # Flatten
            nn.Flatten(),
            nn.Linear(256 * 16, 1) # Output scalar score
        )

    def forward(self, x):
        return self.net(x)
