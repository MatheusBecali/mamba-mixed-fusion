# -*- coding: utf-8 -*-
"""
-------------------------------------
Authors: Matheus Becali Rocha,
         Gustavo Barcelos Dettogni
Email: matheusbecali@gmail.com,
       gustavobdettogni@gmail.com, 
-------------------------------------
"""

import torch
import pandas as pd

from torch import nn
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.data import Dataset
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score)

from utils import compute_auc


class TabularDataset(Dataset):
    """
    Custom Dataset class for tabular data with separate handling of numerical and categorical features.
    - X: DataFrame containing the features
    - y: Series or array-like containing the target labels
    - numerical_features: List of column names for numerical features
    - categorical_features: List of column names for categorical features
    This class converts the features and labels into PyTorch tensors and provides a way to access 
    them in a format suitable for training the model.
    """
    def __init__(self, X, y, numerical_features, categorical_features):
        self.num_data = [
            torch.tensor(X[col].values, dtype=torch.float32).unsqueeze(1)
            for col in numerical_features
        ]
        self.cat_data = [
            torch.tensor(X[col].values, dtype=torch.long) for col in categorical_features
        ]

        if isinstance(y, pd.DataFrame):
            self.labels = torch.tensor(y.iloc[:, 0].values, dtype=torch.long)
        elif isinstance(y, pd.Series):
            self.labels = torch.tensor(y.values, dtype=torch.long)
        else:
            self.labels = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        num_feats = [feat[idx] for feat in self.num_data]
        cat_feats = [feat[idx] for feat in self.cat_data]
        return num_feats, cat_feats, self.labels[idx]
    

def collate_fn(batch):
    """
    Custom collate function to handle batches of tabular data with separate numerical and categorical features.
     - batch: List of tuples (num_feats, cat_feats, label) for each sample in the batch
     - Returns: Tuple of (num_features, cat_features, labels) where
        - num_features: List of tensors for each numerical feature (shape: [batch_size, 1])
        - cat_features: List of tensors for each categorical feature (shape: [batch_size])
        - labels: Tensor of shape [batch_size] with class labels
     This function stacks the features and labels appropriately for input into the model.
    """
    num_feats_list = []
    cat_feats_list = []
    labels_list = []
    for num_feats, cat_feats, label in batch:
        num_feats_list.append(num_feats)
        cat_feats_list.append(cat_feats)
        labels_list.append(label)
        
    num_features = [[item[i] for item in num_feats_list] for i in range(len(num_feats_list[0]))]
    cat_features = [[item[i] for item in cat_feats_list] for i in range(len(cat_feats_list[0]))]
    num_features = [torch.stack(feat) for feat in num_features]
    cat_features = [torch.stack(feat) for feat in cat_features]
    labels = torch.stack(labels_list)
    return num_features, cat_features, labels


def data_parallel_model(model, verbose=True):
    """Utility function to set up the model for data parallel training."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        m_gpu = torch.cuda.device_count()
        if m_gpu > 1:
            if verbose:
                print("The training will be carry out using {} GPUs:".format(m_gpu))
                for g in range(m_gpu):
                    print(torch.cuda.get_device_name(g))

            model = nn.DataParallel(model)
        else:
            if verbose:
                print("The training will be carry out using 1 GPU:")
                print(torch.cuda.get_device_name(0))
            else:
                pass
    else:
        if verbose:
            print("The training will be carry out using CPU")
        device = torch.device("cpu")
    model.to(device)
    return model, device


def evaluate(model, dataloader, criterion, device, desc="Validation"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=desc, leave=False)
        for num_feats, cat_feats, labels in pbar:
            num_feats = [f.to(device) for f in num_feats]
            cat_feats = [f.to(device) for f in cat_feats]
            labels = labels.to(device)
            outputs = model(num_feats, cat_feats, [])
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            probs = F.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader)
    acc = accuracy_score(all_labels, all_preds)
    bacc = balanced_accuracy_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds, average="weighted")
    precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    auc = compute_auc(all_labels, all_probs)
    
    return avg_loss, acc, bacc, recall, precision, f1, auc