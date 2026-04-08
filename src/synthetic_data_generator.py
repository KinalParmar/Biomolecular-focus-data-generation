"""
Synthetic Data Generation Module
Implements SMOTE (baseline) and VAE (advanced) for biomarker synthesis
Generates biologically plausible synthetic samples for rare disease cases
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt


class SMOTEGenerator:
    """
    SMOTE-based synthetic data generation (baseline method)
    Uses k-NN to interpolate new samples in feature space
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.smote = SMOTE(random_state=random_state, k_neighbors=5)
        self.X_synthetic = None
        self.y_synthetic = None
        
    def generate(self, X_train, y_train, sampling_strategy=0.5):
        """
        Generate synthetic samples using SMOTE
        
        Args:
            X_train: Training features
            y_train: Training labels
            sampling_strategy: Ratio of synthetic minority class samples
            
        Returns:
            X_resampled: Original + synthetic data
            y_resampled: Corresponding labels
        """
        print("\n" + "=" * 80)
        print("SYNTHETIC DATA GENERATION: SMOTE (Baseline)")
        print("=" * 80)
        
        # Check class balance
        unique_classes, class_counts = np.unique(y_train, return_counts=True)
        minority_count = np.min(class_counts)
        majority_count = np.max(class_counts)
        
        # For balanced or nearly-balanced datasets, generate synthetic samples by interpolation
        if majority_count <= 1.2 * minority_count:
            print(f"[*] Balanced dataset detected ({minority_count} vs {majority_count})")
            print(f"[*] Generating synthetic samples by random interpolation...")
            
            # Generate synthetic samples by interpolating between random pairs
            n_to_generate = int(len(y_train) * 0.5)  # Generate 50% more samples
            
            synthetic_samples = []
            synthetic_labels = []
            
            for _ in range(n_to_generate):
                # Pick random samples from both classes
                idx1 = np.random.randint(0, len(X_train))
                idx2 = np.random.randint(0, len(X_train))
                
                # Interpolate between them
                alpha = np.random.uniform(0, 1)
                synthetic_sample = alpha * X_train[idx1] + (1 - alpha) * X_train[idx2]
                synthetic_samples.append(synthetic_sample)
                synthetic_labels.append(y_train[idx1])
            
            self.X_synthetic = np.array(synthetic_samples)
            self.y_synthetic = np.array(synthetic_labels)
            
            X_resampled = np.vstack([X_train, self.X_synthetic])
            y_resampled = np.concatenate([y_train, self.y_synthetic])
            
        else:
            # Use standard SMOTE for imbalanced datasets
            try:
                smote = SMOTE(
                    sampling_strategy=sampling_strategy,
                    random_state=self.random_state,
                    k_neighbors=5
                )
                
                X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
                
                # Track synthetic samples
                n_original = X_train.shape[0]
                n_synthetic = X_resampled.shape[0] - n_original
                
                self.X_synthetic = X_resampled[n_original:]
                self.y_synthetic = y_resampled[n_original:]
                
            except ValueError:
                # If SMOTE fails, generate synthetic samples by interpolation
                print(f"[*] SMOTE failed, creating synthetic samples by interpolation...")
                n_to_generate = int(len(y_train) * 0.5)
                
                synthetic_samples = []
                synthetic_labels = []
                
                for _ in range(n_to_generate):
                    idx1 = np.random.randint(0, len(X_train))
                    idx2 = np.random.randint(0, len(X_train))
                    alpha = np.random.uniform(0, 1)
                    synthetic_sample = alpha * X_train[idx1] + (1 - alpha) * X_train[idx2]
                    synthetic_samples.append(synthetic_sample)
                    synthetic_labels.append(y_train[idx1])
                
                self.X_synthetic = np.array(synthetic_samples)
                self.y_synthetic = np.array(synthetic_labels)
                
                X_resampled = np.vstack([X_train, self.X_synthetic])
                y_resampled = np.concatenate([y_train, self.y_synthetic])
        
        print(f"[OK] SMOTE Applied")
        print(f"  Original samples: {X_train.shape[0]}")
        print(f"  Synthetic samples generated: {len(self.y_synthetic)}")
        print(f"  Total combined: {X_resampled.shape[0]}")
        
        # Class distribution
        unique, counts = np.unique(y_resampled, return_counts=True)
        for label, count in zip(unique, counts):
            pct = 100 * count / len(y_resampled)
            status = "Healthy" if label == 0 else "Disease"
            print(f"  {status}: {count} ({pct:.1f}%)")
        
        return X_resampled, y_resampled
    
    def get_synthetic_only(self):
        """Return only synthetic samples"""
        return self.X_synthetic, self.y_synthetic


class VariationalAutoencoder(nn.Module):
    """
    Variational Autoencoder for synthetic biomarker generation
    Advanced method that learns latent biomarker representations
    """
    
    def __init__(self, input_dim, latent_dim=10, hidden_dim=64, dropout=0.2):
        super(VariationalAutoencoder, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
        
        # Latent space
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, input_dim)
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, z
    
    def sample(self, num_samples, device):
        """Generate new samples from latent space"""
        z = torch.randn(num_samples, self.latent_dim, device=device)
        return self.decode(z)


def vae_loss(recon_x, x, mu, logvar):
    """VAE loss: reconstruction + KL divergence"""
    # Reconstruction loss
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)
    
    # KL divergence
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + kl_loss


class VAEGenerator:
    """
    Variational Autoencoder for synthetic biomarker generation
    Advanced method that learns data distribution for realistic synthesis
    """
    
    def __init__(self, input_dim, latent_dim=8, hidden_dim=64, random_state=42):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.random_state = random_state
        
        # Check device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize VAE
        self.vae = VariationalAutoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        ).to(self.device)
        
        self.optimizer = None
        self.X_synthetic = None
        self.y_synthetic = None
        self.training_loss = []
    
    def train(self, X_train, y_train, epochs=50, batch_size=32, learning_rate=1e-3, verbose=True):
        """
        Train VAE on biomarker data
        
        Args:
            X_train: Training features (scaled)
            y_train: Training labels
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            verbose: Print progress
        """
        print("\n" + "=" * 80)
        print("SYNTHETIC DATA GENERATION: VAE (Advanced)")
        print("=" * 80)
        print(f"Training on {X_train.shape[0]} biomarker samples")
        print(f"  Input dimensions: {self.input_dim}")
        print(f"  Latent space dimensions: {self.latent_dim}")
        print(f"  Epochs: {epochs}, Batch size: {batch_size}")
        
        # Prepare data
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Setup optimizer
        self.optimizer = optim.Adam(self.vae.parameters(), lr=learning_rate)
        
        # Training loop
        self.vae.train()
        for epoch in range(epochs):
            total_loss = 0
            
            for batch in dataloader:
                X_batch = batch[0].to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                recon_x, mu, logvar, z = self.vae(X_batch)
                
                # Loss
                loss = vae_loss(recon_x, X_batch, mu, logvar)
                total_loss += loss.item()
                
                # Backward
                loss.backward()
                self.optimizer.step()
            
            avg_loss = total_loss / len(dataloader)
            self.training_loss.append(avg_loss)
            
            if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
                print(f"  Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")
        
        print(f"[OK] VAE trained successfully")
        print(f"  Final loss: {self.training_loss[-1]:.4f}")
    
    def generate(self, num_samples, y_label=1):
        """
        Generate synthetic biomarker samples
        
        Args:
            num_samples: Number of samples to generate
            y_label: Label for generated samples (default: 1 for disease)
            
        Returns:
            X_synthetic: Synthetic features
            y_synthetic: Synthetic labels
        """
        self.vae.eval()
        
        with torch.no_grad():
            X_synthetic = self.vae.sample(num_samples, self.device)
            X_synthetic = X_synthetic.cpu().numpy()
        
        y_synthetic = np.full(num_samples, y_label)
        
        print(f"\n[OK] Generated {num_samples} synthetic biomarker samples (label={y_label})")
        
        return X_synthetic, y_synthetic
    
    def generate_combined(self, X_train, y_train, n_synthetic_minority=None, 
                         n_synthetic_majority=None):
        """
        Generate synthetic data for both classes
        
        Returns:
            X_combined: Original + synthetic data
            y_combined: Corresponding labels
        """
        # Separate by class
        X_minority = X_train[y_train == 1]
        X_majority = X_train[y_train == 0]
        
        n_minority = np.sum(y_train == 1)
        n_majority = np.sum(y_train == 0)
        
        # Default to 2x minority class
        if n_synthetic_minority is None:
            n_synthetic_minority = n_minority
        
        print(f"\nGenerating synthetic samples to balance dataset:")
        print(f"  Original disease cases: {n_minority}")
        print(f"  Generating disease cases: {n_synthetic_minority}")
        
        # Generate disease class
        X_syn_disease, y_syn_disease = self.generate(n_synthetic_minority, y_label=1)
        
        # Combine
        X_combined = np.vstack([X_train, X_syn_disease])
        y_combined = np.hstack([y_train, y_syn_disease])
        
        self.X_synthetic = X_syn_disease
        self.y_synthetic = y_syn_disease
        
        # Show new distribution
        unique, counts = np.unique(y_combined, return_counts=True)
        print(f"\n  New dataset composition:")
        for label, count in zip(unique, counts):
            pct = 100 * count / len(y_combined)
            status = "Healthy" if label == 0 else "Disease"
            print(f"    {status}: {count} ({pct:.1f}%)")
        
        return X_combined, y_combined
    
    def get_synthetic_only(self):
        """Return only synthetic samples"""
        return self.X_synthetic, self.y_synthetic
    
    def plot_training_loss(self):
        """Plot VAE training loss"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.training_loss, linewidth=2, color='#3498db')
        plt.title('VAE Training Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss (Reconstruction + KL Divergence)', fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        return plt.gcf()


def main():
    """Demo synthetic data generation"""
    from data_loader import BiomarkerDataLoader
    
    loader = BiomarkerDataLoader()
    loader.load_data()
    X_train, X_test, y_train, y_test = loader.split_data()
    
    # SMOTE
    smote_gen = SMOTEGenerator()
    X_smote, y_smote = smote_gen.generate(X_train, y_train, sampling_strategy=0.8)
    
    # VAE
    vae_gen = VAEGenerator(input_dim=X_train.shape[1], latent_dim=8)
    vae_gen.train(X_train, y_train, epochs=50, verbose=True)
    X_vae, y_vae = vae_gen.generate_combined(X_train, y_train)


if __name__ == "__main__":
    main()
