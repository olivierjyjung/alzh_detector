import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


class ADDataset(Dataset):
    def __init__(self, speech_emb_path, csv_path, label_col='label'):
        # using speech emb only is exists
        if speech_emb_path is not None:
            self.speech_embeddings = np.load(speech_emb_path)
        else:
            self.speech_embeddings = None
        
        df = pd.read_csv(csv_path)
        
        labels = df[label_col].values
        # 0: CN, 1: AD
        self.labels = np.array([1 if label == 'ad' else 0 for label in labels])
        
        # Drop non-feature columns (file_id and label)
        drop_cols = ['file_id', label_col]
        self.features = df.drop(columns=drop_cols).values.astype(np.float32)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        if self.speech_embeddings is not None:
            speech_emb = torch.FloatTensor(self.speech_embeddings[idx])
        else:
            speech_emb = None
        features = torch.FloatTensor(self.features[idx])
        label = torch.LongTensor([self.labels[idx]])[0]
        if self.speech_embeddings is not None:
            return speech_emb, features, label
        else:
            return features, label

