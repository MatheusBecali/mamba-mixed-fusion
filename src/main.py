# -*- coding: utf-8 -*-
"""
-------------------------------------
Authors: Matheus Becali Rocha,
         Gustavo Barcelos Dettogni
Email: matheusbecali@gmail.com,
       gustavobdettogni@gmail.com, 
-------------------------------------
"""

import gc
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from deeptab.base_models import Mambular
from deeptab.base_models import MambAttention
from deeptab.configs import DefaultMambularConfig
from deeptab.configs import DefaultMambAttentionConfig
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm import tqdm


from utils import features_setting, save_results_to_csv, parse_args
from training import TabularDataset, collate_fn, data_parallel_model, evaluate

from explain_chunk import shap_explain


def compute_class_weights(labels, num_classes):
    """Compute inverse-frequency weights aligned with integer-encoded labels."""
    if isinstance(labels, pd.DataFrame):
        labels = labels.iloc[:, 0]

    labels = np.asarray(labels, dtype=np.int64)
    class_counts = np.bincount(labels, minlength=num_classes)
    class_weights = np.zeros(num_classes, dtype=np.float32)

    valid_classes = class_counts > 0
    class_weights[valid_classes] = class_counts.sum() / class_counts[valid_classes]

    return class_counts, class_weights


def load_best_params(csv_path: str, model_type: str) -> dict:
    """
    Carrega os melhores hiperparâmetros do CSV gerado pelo mambular_run_optuna.py,
    filtrando pelo model_type correspondente.
    Retorna um dicionário com os valores já convertidos para os tipos corretos.
    """
    df = pd.read_csv(csv_path)

    # Todos os folds compartilham os mesmos hiperparâmetros — pega o primeiro
    row = df.iloc[0].to_dict()

    # Garantir tipos corretos
    if "lr" in row:
        row["lr"] = float(row["lr"])
    if "d_model" in row:
        row["d_model"] = int(row["d_model"])
    if "n_layers" in row:
        row["n_layers"] = int(row["n_layers"])
    if "d_conv" in row:
        row["d_conv"] = int(row["d_conv"])
    if "n_attention_layers" in row and not pd.isna(row["n_attention_layers"]):
        row["n_attention_layers"] = int(row["n_attention_layers"])

    return row


def _build_model(model_type, best_params, num_feature_info, cat_feature_info, NUM_CLASSES):
    """Instancia o modelo correto com os hiperparâmetros fornecidos."""
    if model_type == "mambular":
        config = DefaultMambularConfig(
            d_model=best_params["d_model"],
            n_layers=best_params["n_layers"],
            d_conv=best_params["d_conv"],
        )
        return Mambular((num_feature_info, cat_feature_info, {}), num_classes=NUM_CLASSES, config=config)
    elif model_type == "mamb_attention":
        config = DefaultMambAttentionConfig(
            d_model=best_params["d_model"],
            n_layers=best_params["n_layers"],
            d_conv=best_params["d_conv"],
            n_attention_layers=best_params.get("n_attention_layers", 2),
        )
        return MambAttention((num_feature_info, cat_feature_info, {}), num_classes=NUM_CLASSES, config=config)
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Must be 'mambular' or 'mamb_attention'.")


def main(
        model_name="mambanvidia",
        dataset_name="padufes",
        model_type="mambular",
        best_params_path: str = None,
        generate_shap: bool = True,
        k_folds: int = 5,
        seed: int = 42,
        num_epochs: int = 150,
        patience: int = 15,
        batch_size: int = 30,
        checkpoint_dir: str = "best-checkpoint",
        results_dir: str = "results",
    ):
    """
    Main function to run the training and evaluation of the Mambular or MambAttention model on a specified dataset.
    """

    df_train = pd.read_csv(f"./dataset/{model_name}_{dataset_name}_parsed_with_prob.csv")
    df_test = pd.read_csv(f"./dataset/{model_name}_{dataset_name}_parsed_test_with_prob.csv")

    dict_ = features_setting(dataset_name=dataset_name)
    categorical_features = dict_["categorical_features"]
    numerical_features = dict_["numerical_features"]
    target = dict_["target"]
    _labels_name = dict_["class"]

    X_cv = df_train[numerical_features + categorical_features]
    y_cv = df_train[target]
    X_test = df_test[numerical_features + categorical_features]
    y_test = df_test[target]

    # Carregar melhores hiperparâmetros do Optuna
    if best_params_path is not None:
        best_params = load_best_params(best_params_path, model_type)
        print(f"\nHiperparâmetros carregados de: {best_params_path} - {model_type} model")
        print(f"  lr:                {best_params['lr']}")
        print(f"  d_model:           {best_params['d_model']}")
        print(f"  n_layers:          {best_params['n_layers']}")
        print(f"  d_conv:            {best_params['d_conv']}")
        if "n_attention_layers" in best_params and model_type == "mamb_attention":
            print(f"  n_attention_layers:{best_params['n_attention_layers']}")
    else:
        best_params = {"lr": 0.001, "d_model": 64, "n_layers": 4, "d_conv": 4}
        print("\nNenhum best_params_path fornecido. Usando hiperparâmetros padrão.")

    LR_INIT = best_params["lr"]
    _sched_factor = 0.1
    _sched_min_lr = 1e-6
    _sched_patience = 10

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print(f"\n{'=' * 100}")
    print(f"Iniciando {k_folds}-Fold Cross-Validation")
    print(f"{'=' * 100}\n")

    test_loss = []
    accuracy = []
    balancedAccuracyScore = []
    recall = []
    precision = []
    f1 = []
    auc = []

    # Guardar info para recriar o modelo no SHAP (fora do loop de folds)
    last_num_feature_info = None
    last_cat_feature_info = None
    NUM_CLASSES = y_cv.nunique()
    
    #for fold, (train_idx, valid_idx) in enumerate(kf.split(X_cv, y_cv)):
    for fold in range(0, k_folds):
        
        X_train = X_cv.loc[df_train["folder"] != fold + 1].reset_index(drop=True)
        y_train = y_cv.loc[df_train["folder"] != fold + 1].reset_index(drop=True)
        X_valid = X_cv.loc[df_train["folder"] == fold + 1].reset_index(drop=True)
        y_valid = y_cv.loc[df_train["folder"] == fold + 1].reset_index(drop=True)

        print(f"\n{'#' * 100}")
        print(f"FOLD {fold + 1}/{k_folds}")
        print(f"{'#' * 100}\n")

        print(f"Train size: {len(X_train)}, Val size: {len(X_valid)}, Test size: {len(X_test)}")

        num_feature_info = {
            f"num_{i}": {"preprocessing": "imputer -> minmax -> ple", "dimension": 1, "categories": None}
            for i in range(len(numerical_features))
        }
        cat_feature_info = {
            f"cat_{i}": {
                "preprocessing": "imputer -> continuous_ordinal",
                "dimension": 1,
                "categories": int(df_train[categorical_features[i]].max()) + 1,
            }
            for i in range(len(categorical_features))
        }
        last_num_feature_info = num_feature_info
        last_cat_feature_info = cat_feature_info

        train_dataset = TabularDataset(X_train, y_train, numerical_features, categorical_features)
        val_dataset = TabularDataset(X_valid, y_valid, numerical_features, categorical_features)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        print(f"Num. Classes: {NUM_CLASSES}")

        model = _build_model(model_type, best_params, num_feature_info, cat_feature_info, NUM_CLASSES)
        model, device = data_parallel_model(model, verbose=False)
        class_counts, class_weights = compute_class_weights(y_train, NUM_CLASSES)

        print(f"{pd.Series(class_counts, index=_labels_name)}\n")
        print(f"{pd.Series(class_weights, index=_labels_name).round(3)}\n")

        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
        )
        optimizer = optim.Adam(model.parameters(), lr=LR_INIT, weight_decay=0.001)
        scheduler_lr = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=_sched_factor,
            min_lr=_sched_min_lr,
            patience=_sched_patience,
        )

        best_val_bacc = 0
        best_epoch = 0
        epochs_no_improve = 0

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0
            all_preds = []
            all_labels = []
            all_probs = []

            pbar = tqdm(train_loader, desc=f"Fold {fold + 1} | Epoch {epoch + 1}/{num_epochs} [Train]", leave=True)

            for num_feats, cat_feats, labels in pbar:
                num_feats = [f.to(device) for f in num_feats]
                cat_feats = [f.to(device) for f in cat_feats]
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(num_feats, cat_feats, [])
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                probs = F.softmax(outputs, dim=1)
                all_probs.extend(probs.detach().cpu().numpy())

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            train_loss = epoch_loss / len(train_loader)
            train_bacc = balanced_accuracy_score(all_labels, all_preds)

            val_loss, val_acc, val_bacc, val_recall, val_precision, val_f1, val_auc = evaluate(
                model, val_loader, criterion, device, desc=f"Fold {fold + 1} | Epoch {epoch + 1}/{num_epochs} [Val]"
            )
            scheduler_lr.step(val_loss)

            print(f"\n{'=' * 100}")
            print(f"Fold {fold + 1} | Epoch [{epoch + 1}/{num_epochs}]")
            print(f"TRAIN - Loss: {train_loss:.4f} | BACC: {train_bacc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
            print(f"VAL   - Loss: {val_loss:.4f} | BACC: {val_bacc:.4f}")

            if val_bacc > best_val_bacc:
                best_val_bacc = val_bacc
                best_epoch = epoch + 1
                epochs_no_improve = 0
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"{model_name}_{dataset_name}_{model_type}_best_model_fold{fold + 1}.pth"))
            else:
                epochs_no_improve += 1
                print(f"Sem melhoria por {epochs_no_improve} época(s) (melhor BACC: {best_val_bacc:.4f})")

            if epochs_no_improve >= patience:
                print(f"Early stopping: {patience} épocas sem melhoria na BACC de validação")
                break

        # Teste final com o melhor modelo do fold
        test_dataset = TabularDataset(X_test, y_test, numerical_features, categorical_features)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        model.load_state_dict(torch.load(os.path.join(checkpoint_dir, f"{model_name}_{dataset_name}_{model_type}_best_model_fold{fold + 1}.pth")))
        test_epoch_loss, test_epoch_acc, test_epoch_bacc, test_epoch_recall, test_epoch_precision, test_epoch_f1, test_epoch_auc = evaluate(
            model, test_loader, criterion, device, desc=f"Testing Fold {fold + 1}"
        )

        test_loss.append(test_epoch_loss)
        accuracy.append(test_epoch_acc)
        balancedAccuracyScore.append(test_epoch_bacc)
        recall.append(test_epoch_recall)
        precision.append(test_epoch_precision)
        f1.append(test_epoch_f1)
        auc.append(test_epoch_auc)

        print(f"TEST  - Loss: {test_epoch_loss:.4f} | BACC: {test_epoch_bacc:.4f}")
        print(f"{'=' * 100}\n")

        fold_csv_filename = f'./results/{dataset_name}_kfold_metrics.csv'
        fold_results_data = {
            'Fold': fold + 1,
            'Dataset': dataset_name,
            'model_name': model_name,
            'model_type': model_type,
            '_batch_size': batch_size,
            'lr': best_params["lr"],
            'd_model': best_params["d_model"],
            'n_layers': best_params["n_layers"],
            'd_conv': best_params["d_conv"],
            'n_attention_layers': best_params.get("n_attention_layers") if model_type == "mamb_attention" else None,
            'Test - loss': test_epoch_loss,
            'Test - Accuracy Score': test_epoch_acc,
            'Test - Balanced Accuracy Score': test_epoch_bacc,
            'Test - Precision Score': test_epoch_precision,
            'Test - Recall Score': test_epoch_recall,
            'Test - F1 Score': test_epoch_f1,
            'Test - AUC Score': test_epoch_auc,
        }
        fold_header = list(fold_results_data.keys())
        save_results_to_csv(fold_csv_filename, fold_results_data, fold_header)
        
        # Liberar modelo e otimizador ao fim de cada fold
        optimizer.zero_grad(set_to_none=True)
        del optimizer, model, train_loader, val_loader, train_dataset, val_dataset
        torch.cuda.empty_cache()
        gc.collect()

    # Salvar resultados gerais
    general_csv_filename = f'./results/{dataset_name}_results.csv'
    general_results_data = {
        'Dataset': dataset_name,
        'model_name': model_name,
        'model_type': model_type,
        '_batch_size': batch_size,
        'lr': best_params["lr"],
        'd_model': best_params["d_model"],
        'n_layers': best_params["n_layers"],
        'd_conv': best_params["d_conv"],
        'n_attention_layers': best_params.get("n_attention_layers") if model_type == "mamb_attention" else None,
        'loss - mean': np.mean(test_loss),
        'loss - std': np.std(test_loss),
        'Accuracy Score - mean': np.mean(accuracy),
        'Accuracy Score - std': np.std(accuracy),
        'Balanced Accuracy Score - mean': np.mean(balancedAccuracyScore),
        'Balanced Accuracy Score - std': np.std(balancedAccuracyScore),
        'Precision Score - mean': np.mean(precision),
        'Precision Score - std': np.std(precision),
        'Recall Score - mean': np.mean(recall),
        'Recall Score - std': np.std(recall),
        'F1 Score - mean': np.mean(f1),
        'F1 Score - std': np.std(f1),
        'AUC Score - mean': np.mean(auc),
        'AUC Score - std': np.std(auc),
    }
    general_header = list(general_results_data.keys())
    save_results_to_csv(general_csv_filename, general_results_data, general_header)
    print(f"Resultados salvos em ./results/{dataset_name}_results.csv")

    best_fold_idx = np.argmax(balancedAccuracyScore)
    print(f"\nMelhor fold: {best_fold_idx + 1} com Balanced Accuracy Score: {balancedAccuracyScore[best_fold_idx]:.4f}")


    #  SHAP: carregar o melhor fold do zero, fora do loop
    if generate_shap:
        print("\nGerando explicações SHAP...")

        # Garantir GPU limpa antes do SHAP
        torch.cuda.empty_cache()
        gc.collect()

        # Recriar modelo limpo e carregar o checkpoint do fold 1
        shap_model = _build_model(model_type, best_params, last_num_feature_info, last_cat_feature_info, NUM_CLASSES)
        shap_checkpoint = os.path.join(checkpoint_dir, f"{model_name}_{dataset_name}_{model_type}_best_model_fold{best_fold_idx+1}.pth")
        state_dict = torch.load(shap_checkpoint, map_location="cpu")
        # Remover prefixo "module." gerado pelo DataParallel, se existir
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        shap_model.load_state_dict(state_dict)
        shap_model.to(torch.device("cuda:0"))  # modelo vai pra GPU ANTES do shap_explain
        shap_model.eval()

        # DataLoader de teste com batch maior (sem treino, menos pressão)
        shap_test_dataset = TabularDataset(X_test, y_test, numerical_features, categorical_features)
        shap_test_loader = DataLoader(shap_test_dataset, batch_size=30, shuffle=False, collate_fn=collate_fn)
        shap_background_dataset = TabularDataset(X_cv, y_cv, numerical_features, categorical_features)
        shap_background_loader = DataLoader(
            shap_background_dataset, batch_size=256, shuffle=False, collate_fn=collate_fn
        )

        shap_explain(
            model=shap_model,
            test_data_loader=shap_test_loader,
            background_data_loader=shap_background_loader,
            columns=numerical_features + categorical_features,
            labels=_labels_name,
            device=torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"),
            n_numerical=len(numerical_features),
            n_categorical=len(categorical_features),
            save_path=f"./results/{model_name}_{dataset_name}_{model_type}_shap",
            n_background=10,
        )

        del (
            shap_model,
            shap_test_loader,
            shap_test_dataset,
            shap_background_loader,
            shap_background_dataset,
        )
        torch.cuda.empty_cache()
        gc.collect()
        print("Explicações SHAP geradas e salvas.")



if __name__ == "__main__":
    args = parse_args()

    best_params_path = args.best_params_path
    if best_params_path is None:
        best_params_path = f"./results/optuna/{args.dataset}_{args.model_name}_{args.model_type}_best_params.csv"

    if best_params_path is not None and not os.path.exists(best_params_path):
        print(f"AVISO: {best_params_path} não encontrado. Usando hiperparâmetros padrão.")
        best_params_path = None

    main(
        model_name=args.model_name,
        dataset_name=args.dataset,
        model_type=args.model_type,
        best_params_path=best_params_path,
        generate_shap=args.generate_shap,
        k_folds=args.k_folds,
        seed=args.seed,
        num_epochs=args.num_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
    )
