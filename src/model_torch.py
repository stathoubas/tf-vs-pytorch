import torch
import torch.nn as nn


class CategoricalRegressionModel(nn.Module):
    """
    PyTorch model equivalent to the TensorFlow model:
    - 3 categorical inputs with embeddings (3, 32, 32)
    - Concatenated embeddings
    - Linear layers: 128 → 64 → 32 → 16 → 1
    - BatchNorm and Dropout 0.15
    - Regression output
    """
    
    def __init__(self, vocab_sizes, embedding_dims=(3, 32, 32), dropout=0.15):
        """
        Args:
            vocab_sizes: tuple of 3 integers, vocabulary sizes for each categorical input
            embedding_dims: tuple of 3 integers, embedding dimensions (default: (3, 32, 32))
            dropout: dropout rate (default: 0.15)
        """
        super(CategoricalRegressionModel, self).__init__()
        
        # Embedding layers for 3 categorical inputs
        self.weekday_emb = nn.Embedding(vocab_sizes[0], embedding_dims[0])
        self.time_emb = nn.Embedding(vocab_sizes[1], embedding_dims[1])
        self.zone_emb = nn.Embedding(vocab_sizes[2], embedding_dims[2])
        
        # Calculate concatenated embedding size
        concat_size = sum(embedding_dims)  # 3 + 32 + 32 = 67
        
        # Fully connected layers: 128 → 64 → 32 → 16 → 1
        self.fc1 = nn.Linear(concat_size, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(dropout)
        
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        
        self.fc4 = nn.Linear(32, 16)
        
        self.fc5 = nn.Linear(16, 1)  # Regression output
        
        self.relu = nn.ReLU()
    
    def forward(self, weekday, time, zone):
        """
        Forward pass
        
        Args:
            weekday: tensor of shape (batch_size, 1) or (batch_size,)
            time: tensor of shape (batch_size, 1) or (batch_size,)
            zone: tensor of shape (batch_size, 1) or (batch_size,)
        
        Returns:
            tensor of shape (batch_size, 1) - regression output
        """
        # Handle input shape: squeeze if needed (in case input is (batch_size, 1))
        if weekday.dim() > 1:
            weekday = weekday.squeeze(1)
        if time.dim() > 1:
            time = time.squeeze(1)
        if zone.dim() > 1:
            zone = zone.squeeze(1)
        
        # Embeddings
        weekday_emb = self.weekday_emb(weekday)  # (batch_size, 3)
        time_emb = self.time_emb(time)  # (batch_size, 32)
        zone_emb = self.zone_emb(zone)  # (batch_size, 32)
        
        # Concatenate embeddings
        x = torch.cat([weekday_emb, time_emb, zone_emb], dim=1)  # (batch_size, 67)
        
        # Fully connected layers with BatchNorm and Dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        
        x = self.fc4(x)
        x = self.relu(x)
        
        # Regression output (no activation)
        output = self.fc5(x)
        
        return output

print(help(CategoricalRegressionModel))

#Note: forward method could be rewritten with torch.nn.functional for activation functions (see https://www.youtube.com/watch?v=OiyZXdnLHcI )