import torch
from torch.utils.data import Dataset
import numpy as np

class VibrationDataset(Dataset):
    def __init__(self, sample_length=1024, total_signal_length=262144, num_samples=5000):
        super().__init__()
        self.sample_length = sample_length
        self.num_samples = num_samples
        
        # Generate synthetic master signal
        # Simulating a structure with natural frequencies
        t = np.linspace(0, 256, total_signal_length)
        
        # Frequencies: e.g., 5Hz, 12Hz, 25Hz
        # Add random phase shifts
        s1 = np.sin(2 * np.pi * 5 * t + np.random.uniform(0, 2*np.pi))
        s2 = 0.5 * np.sin(2 * np.pi * 12 * t + np.random.uniform(0, 2*np.pi))
        s3 = 0.2 * np.sin(2 * np.pi * 25 * t + np.random.uniform(0, 2*np.pi))
        
        # Add some impacts/transients
        events = np.zeros_like(t)
        num_events = 50
        event_indices = np.random.randint(0, total_signal_length, num_events)
        for idx in event_indices:
            # Simple decaying exponential impulse
            end_idx = min(idx + 1000, total_signal_length)
            local_t = np.linspace(0, 1, end_idx - idx)
            events[idx:end_idx] += 3.0 * np.exp(-5 * local_t) * np.sin(2 * np.pi * 50 * local_t)

        noise = np.random.normal(0, 0.1, total_signal_length)
        
        self.full_signal = s1 + s2 + s3 + events + noise
        
        # Normalize to [-1, 1] for Tanh generator
        self.full_signal = self.full_signal / np.max(np.abs(self.full_signal))
        self.full_signal = self.full_signal.astype(np.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Random crop from the full signal
        start = np.random.randint(0, len(self.full_signal) - self.sample_length)
        segment = self.full_signal[start : start + self.sample_length]
        
        # Add a dimension for channels: (1, 1024)
        return torch.tensor(segment).unsqueeze(0)
