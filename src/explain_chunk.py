# -*- coding: utf-8 -*-
"""
-------------------------------------
Authors: Matheus Becali Rocha,
         Gustavo Barcelos Dettogni
Email: matheusbecali@gmail.com,
       gustavobdettogni@gmail.com, 
-------------------------------------
"""


import matplotlib.pyplot as plt
import shap
import torch
import numpy as np
import pandas as pd
from pathlib import Path


from deeptab.base_models import Mambular
from deeptab.base_models import MambAttention

import torch.nn.functional as F


def _loader_to_numpy(data_loader):
    """Converte um DataLoader tabular em uma matriz única (num + cat)."""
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
    Wrapper que adapta Mambular/MambAttention para uso com SHAP KernelExplainer.
    Recebe numpy array (batch, n_num + n_cat), separa as features e retorna probs.
    Roda sempre em GPU (cuda:0), liberando cache após cada chamada para evitar OOM.
    """
    def __init__(self, model, n_numerical, n_categorical, device):
        self.n_numerical = n_numerical
        self.n_categorical = n_categorical
        self.device = device if device is not None else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        # Unwrap DataParallel se necessário e fixar em uma GPU só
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
        MINI_BATCH = 30  # process 32 rows at a time through the model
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
    Recombina chunks de SHAP values independente do formato retornado pela versão do SHAP:
      - Lista de arrays : List[array(chunk, n_feat)]    → um array por classe
      - Array 3D        : array(chunk, n_feat, n_classes)
      - Array 2D        : array(chunk, n_feat)           → binário/regressão
    Retorna sempre List[array(N, n_feat)] com len = n_classes.
    """
    first = shap_chunks[0]

    if isinstance(first, list):
        # KernelExplainer multiclasse antigo: List[array(chunk, n_feat)]
        n_classes = len(first)
        return [
            np.concatenate([c[cls] for c in shap_chunks], axis=0)
            for cls in range(n_classes)
        ]
    elif isinstance(first, np.ndarray) and first.ndim == 3:
        # Versões recentes: array(chunk, n_feat, n_classes)
        combined = np.concatenate(shap_chunks, axis=0)   # (N, n_feat, n_classes)
        n_classes = combined.shape[2]
        return [combined[:, :, cls] for cls in range(n_classes)]
    else:
        # Binário ou regressão: array(chunk, n_feat)
        return [np.concatenate(shap_chunks, axis=0)]


def shap_explain(model, test_data_loader, columns=None, labels=None,
                 device=None, save_path="/tmp/shap_output",
                 n_numerical=None, n_categorical=None,
                 n_background=20, chunk_size=50, nsamples=200,
                 background_data_loader=None):
    """
    Gera SHAP values para modelos Mambular/MambAttention.

    Args:
        model:            Modelo PyTorch (Mambular ou MambAttention).
        test_data_loader: DataLoader do conjunto de teste.
        columns:          Lista com nomes das features (num + cat).
        labels:           Lista com nomes das classes.
        device:           Device onde o modelo está alocado.
        save_path:        Diretório para salvar resultados e plots.
        n_numerical:      Número de features numéricas.
        n_categorical:    Número de features categóricas.
        n_background:     Amostras de background para o KernelExplainer (default: 20).
        chunk_size:       Amostras processadas por vez pelo SHAP (default: 50).
        nsamples:         Perturbações por amostra no KernelExplainer (default: 200).
        background_data_loader: DataLoader opcional usado apenas como referência
                               de background. Se omitido, usa o próprio conjunto
                               explicado.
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

    #  Wrapper + KernelExplainer
    wrapper = MambularShapWrapper(
        model=model,
        n_numerical=n_numerical or (n_feat - (n_categorical or 0)),
        n_categorical=n_categorical or 0,
        device=device,
    )

    background = shap.sample(X_background, min(n_background, len(X_background)))
    explainer  = shap.KernelExplainer(wrapper.predict, background)

    #  Calcular SHAP em chunks para evitar OOM 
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

    # Recombinar independente do formato retornado pela versão do SHAP
    shap_values = _recombine_shap_chunks(shap_chunks)

    #  Salvar metadados
    with open(Path(save_path, "columns_name.txt"), "w") as f:
        f.write(str(col_names))
    with open(Path(save_path, "labels_name.txt"), "w") as f:
        f.write(str(labels))
    with open(Path(save_path, "shap_expected_value.txt"), "w") as f:
        f.write(str(explainer.expected_value))

    #  Salvar CSVs e plots por classe
    for i, sv in enumerate(shap_values):
        label_name = labels[i] if (labels and i < len(labels)) else f"class_{i}"

        # CSV com SHAP values locais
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
