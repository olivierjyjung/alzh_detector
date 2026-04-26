import torch
import torch.nn as nn


class SimpleDNN(nn.Module):
    def __init__(self, speech_dim, feature_dim, hidden_dim=128):
        super().__init__()
        self.speech_dim = speech_dim
        input_dim = speech_dim + feature_dim
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 2)
        )
    
    def forward(self, speech_emb, features):
        if self.speech_dim > 0 and speech_emb is not None:
            # Use both speech embeddings and features
            x = torch.cat([speech_emb, features], dim=-1)
        else:
            # Use features only
            x = features
        return self.layers(x)


class AttentionDNN(nn.Module):
    """
    DNN with Attention mechanism to automatically learn feature importance.
    The attention layer assigns weights to each feature, focusing on more discriminative ones.
    """
    def __init__(self, speech_dim, feature_dim, hidden_dim=128):
        super().__init__()
        self.speech_dim = speech_dim
        self.feature_dim = feature_dim
        
        # Attention mechanism for features
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Tanh(),
            nn.Linear(feature_dim, feature_dim),
            nn.Softmax(dim=1)  # Normalize weights to sum to 1
        )
        
        # Main classification network
        input_dim = speech_dim + feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 2)
        )
    
    def forward(self, speech_emb, features):
        # Compute attention weights for features
        attention_weights = self.attention(features)  # [batch_size, feature_dim]
        
        # Apply attention weights to features (element-wise multiplication)
        weighted_features = features * attention_weights
        
        # Combine with speech embeddings if available
        if self.speech_dim > 0 and speech_emb is not None:
            x = torch.cat([speech_emb, weighted_features], dim=-1)
        else:
            x = weighted_features
        
        return self.classifier(x)
    
    def get_attention_weights(self, features):
        """
        Get attention weights for interpretation.
        Returns the importance score for each feature.
        """
        with torch.no_grad():
            attention_weights = self.attention(features)
        return attention_weights

