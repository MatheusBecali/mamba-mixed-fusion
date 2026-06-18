# -*- coding: utf-8 -*-
"""
-------------------------------------
Authors: Matheus Becali Rocha,
         Gustavo Barcelos Dettogni
Email: matheusbecali@gmail.com,
       gustavobdettogni@gmail.com, 
-------------------------------------
"""


import shap
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from deeptab.base_models import Mambular
from deeptab.base_models import MambAttention


def _loader_to_numpy(data_loader):
    """Convert a tabular DataLoader into a single matrix (num + cat)."""
    all_num, all_cat, all_labels = [], [], []
    for num_feats, cat_feats, batch_labels in data_loader:
        num_tensor = torch.stack(num_feats, dim=1).squeeze(-1)
        cat_tensor = torch.stack(cat_feats, dim=1).float()
        all_num.append(num_tensor)
        all_cat.append(cat_tensor)
        all_labels.append(batch_labels)

    if not all_num:
        raise ValueError("DataLoader vazio recebido em shap_explain.")

    num_all = torch.cat(all_num, dim=0)
    cat_all = torch.cat(all_cat, dim=0)
    x_all = torch.cat((num_all, cat_all), dim=1).cpu().numpy()
    y_all = torch.cat(all_labels, dim=0).cpu().numpy()
    return x_all, y_all


class MambularShapWrapper:
    """
    Wrapper that adapts Mambular/MambAttention for use with SHAP KernelExplainer.
    Receives a numpy array (batch, n_num + n_cat), splits the features, and returns probabilities.
    Always runs on GPU (cuda:0), freeing cache after each call to avoid OOM.
    """
    def __init__(self, model, n_numerical, n_categorical, device):
        self.n_numerical = n_numerical
        self.n_categorical = n_categorical
        self.device = device if device is not None else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        # Unwrap DataParallel if needed and pin execution to a single GPU.
        self.model = model.module if hasattr(model, "module") else model
        self.model.to(self.device)
        self.model.eval()


    def _prepare_input(self, x):
        values = x.to_numpy() if isinstance(x, pd.DataFrame) else np.asarray(x)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        return values.astype(np.float32, copy=False)

    def predict(self, X):
        """Mini-batched predict to avoid OOM during SHAP perturbations."""
        values = self._prepare_input(X)
        MINI_BATCH = 30  # Process up to MINI_BATCH rows at a time through the model.
        results = []
        for start in range(0, len(values), MINI_BATCH):
            batch = values[start:start + MINI_BATCH]

            # --- build num_feats / cat_feats as before, but for `batch` ---
            num_feats = [
                torch.as_tensor(batch[:, i], dtype=torch.float32, device=self.device).unsqueeze(1)
                for i in range(self.n_numerical)
            ]
            cat_feats = [
                torch.as_tensor(batch[:, self.n_numerical + i], dtype=torch.long, device=self.device)
                for i in range(self.n_categorical)
            ]

            with torch.no_grad():
                outputs = self.model(num_feats, cat_feats, [])
                probs = torch.softmax(outputs, dim=-1).cpu().numpy()
            results.append(probs)

            # Free GPU memory between mini-batches
            del num_feats, cat_feats, outputs
            torch.cuda.empty_cache()

        return np.concatenate(results, axis=0)


def select_shap_model(model_wrap):
    if isinstance(model_wrap, (Mambular, MambAttention)):
        return model_wrap, type(model_wrap).__name__
    else:
        raise NotImplementedError(f"Modelo {type(model_wrap)} não suportado.")


def _recombine_shap_chunks(shap_chunks):
    """
    Recombine SHAP value chunks regardless of the format returned by the SHAP version:
      - List of arrays  : List[array(chunk, n_feat)]    -> one array per class
      - Array 3D        : array(chunk, n_feat, n_classes)
      - Array 2D        : array(chunk, n_feat)           -> binary/regression
    Always returns List[array(N, n_feat)] with len = n_classes.
    """
    first = shap_chunks[0]

    if isinstance(first, list):
        # Old multiclass KernelExplainer format: List[array(chunk, n_feat)].
        n_classes = len(first)
        return [
            np.concatenate([c[cls] for c in shap_chunks], axis=0)
            for cls in range(n_classes)
        ]
    elif isinstance(first, np.ndarray) and first.ndim == 3:
        # Recent versions: array(chunk, n_feat, n_classes).
        combined = np.concatenate(shap_chunks, axis=0)   # (N, n_feat, n_classes)
        n_classes = combined.shape[2]
        return [combined[:, :, cls] for cls in range(n_classes)]
    else:
        # Binary or regression: array(chunk, n_feat).
        return [np.concatenate(shap_chunks, axis=0)]


def shap_explain(model, test_data_loader, columns=None, labels=None,
                 device=None, save_path="/tmp/shap_output",
                 n_numerical=None, n_categorical=None,
                 n_background=20, chunk_size=50, nsamples=200,
                 background_data_loader=None):
    """
    Generate SHAP values for Mambular/MambAttention models.

    Args:
        model:            PyTorch model (Mambular or MambAttention).
        test_data_loader: Test set DataLoader.
        columns:          List of feature names (num + cat).
        labels:           List of class names.
        device:           Device where the model is allocated.
        save_path:        Directory where results and plots are saved.
        n_numerical:      Number of numerical features.
        n_categorical:    Number of categorical features.
        n_background:     Background samples for KernelExplainer (default: 20).
        chunk_size:       Samples processed at a time by SHAP (default: 50).
        nsamples:         Perturbations per sample in KernelExplainer (default: 200).
        background_data_loader: Optional DataLoader used only as the background
                               reference. If omitted, uses the explained set
                               itself.
    """
    Path(save_path, "plots").mkdir(parents=True, exist_ok=True)

    X_all, _ = _loader_to_numpy(test_data_loader)
    X_background, _ = (
        _loader_to_numpy(background_data_loader)
        if background_data_loader is not None
        else (X_all, None)
    )

    n_feat = X_all.shape[1]
    col_names = columns if (columns and len(columns) == n_feat) else [f"feature_{i}" for i in range(n_feat)]
    df_test = pd.DataFrame(X_all, columns=col_names)

    #  Wrapper + KernelExplainer.
    wrapper = MambularShapWrapper(
        model=model,
        n_numerical=n_numerical or (n_feat - (n_categorical or 0)),
        n_categorical=n_categorical or 0,
        device=device,
    )

    background = shap.sample(X_background, min(n_background, len(X_background)))
    explainer  = shap.KernelExplainer(wrapper.predict, background)

    #  Compute SHAP in chunks to avoid OOM.
    n_chunks = -(-len(X_all) // chunk_size)  # ceil division
    print(f"Calculando SHAP values para {len(X_all)} amostras "
          f"(chunks={n_chunks}, chunk_size={chunk_size}, nsamples={nsamples}, n_background={n_background})...")

    shap_chunks = []
    for start in range(0, len(X_all), chunk_size):
        chunk = X_all[start:start + chunk_size]
        sv = explainer.shap_values(chunk, nsamples=nsamples, silent=True)
        shap_chunks.append(sv)
        torch.cuda.empty_cache()
        print(f"  chunk {len(shap_chunks)}/{n_chunks} concluído")

    # Recombine regardless of the format returned by the SHAP version.
    shap_values = _recombine_shap_chunks(shap_chunks)

    #  Save metadata.
    with open(Path(save_path, "columns_name.txt"), "w") as f:
        f.write(str(col_names))
    with open(Path(save_path, "labels_name.txt"), "w") as f:
        f.write(str(labels))
    with open(Path(save_path, "shap_expected_value.txt"), "w") as f:
        f.write(str(explainer.expected_value))

    #  Save CSVs and plots per class.
    for i, sv in enumerate(shap_values):
        label_name = labels[i] if (labels and i < len(labels)) else f"class_{i}"

        # CSV with local SHAP values.
        pd.DataFrame(sv, columns=col_names).to_csv(
            Path(save_path, f"class_{label_name}_shap_values.csv"), index=False
        )

        # Global SHAP (mean |shap|)
        global_sv = pd.DataFrame({
            "feature": col_names,
            "mean_abs_shap": np.abs(sv).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        global_sv.to_csv(Path(save_path, f"class_{label_name}_global_shap.csv"), index=False)

        # Beeswarm (dot)
        shap.summary_plot(sv, X_all, feature_names=col_names, plot_type="dot", show=False)
        plt.savefig(Path(save_path, "plots", f"class_{label_name}_dot.png"), bbox_inches="tight")
        plt.close()

        # Bar
        shap.summary_plot(sv, X_all, feature_names=col_names, plot_type="bar", show=False)
        plt.savefig(Path(save_path, "plots", f"class_{label_name}_bar.png"), bbox_inches="tight")
        plt.close()

    print(f"SHAP output salvo em: {save_path}")
    return shap_values, df_test
