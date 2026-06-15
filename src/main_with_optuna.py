# -*- coding: utf-8 -*-
"""
-------------------------------------
Authors: Matheus Becali Rocha,
         Gustavo Barcelos Dettogni
Email: matheusbecali@gmail.com,
       gustavobdettogni@gmail.com, 
-------------------------------------
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import optuna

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

def get_labels_frequency (data_csv, col_target, col_single_id, verbose=False):
    """
    This function returns the frequency of each label in the dataset
    :param data_csv (string or pd.DataFrame): the path for a csv or a dataframe already loaded
    :param col_target (string): the name of the target/label column
    :param col_single_id (string): the name any column that is present for all rows in the dataframe
    :param verbose (boolean): a boolean to print or not the frequencies
    return (pd.DataFrame): a dataframe containing the frequency of each label
    """

    # Loading the data_csv
    if isinstance(data_csv, str):
        data_csv = pd.read_csv(data_csv)

    data_ = data_csv.groupby([col_target])[col_single_id].count()
    if (verbose):
        print('### Data summary: ###')
        print(data_)
        print(">> Total samples: {} <<".format(data_.sum()))

    return data_


def objective(trial, df_train, df_test, categorical_features, numerical_features, target, 
              k_folds, seed, num_epochs, patience, batch_size, checkpoint_dir, model_type):
    """
    Função objetivo do Optuna para tuning de hiperparâmetros.
    """
    # Sugestão de hiperparâmetros
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    d_model = trial.suggest_int("d_model", 32, 256, step=8)
    n_layers = trial.suggest_int("n_layers", 2, 10)
    d_conv = trial.suggest_int("d_conv", 2, 16)
    n_attention_layers = trial.suggest_int("n_attention_layers", 1, 4)

    X_cv = df_train[numerical_features + categorical_features]
    y_cv = df_train[target]

    # kf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed)

    fold_baccs = []
    global_step = 0  # Contador global para steps únicos

    # for fold, (train_idx, valid_idx) in enumerate(kf.split(X_cv, y_cv)):
    for fold in range(0, k_folds):

        X_train = X_cv.loc[df_train["folder"] != fold + 1].reset_index(drop=True)
        y_train = y_cv.loc[df_train["folder"] != fold + 1].reset_index(drop=True)
        X_valid = X_cv.loc[df_train["folder"] == fold + 1].reset_index(drop=True)
        y_valid = y_cv.loc[df_train["folder"] == fold + 1].reset_index(drop=True)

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

        train_dataset = TabularDataset(X_train, y_train, numerical_features, categorical_features)
        val_dataset = TabularDataset(X_valid, y_valid, numerical_features, categorical_features)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        NUM_CLASSES = y_cv.nunique()

        # Configurar modelo com hiperparâmetros do trial
        if model_type == "mambular":
            config = DefaultMambularConfig(
                d_model=d_model,
                n_layers=n_layers,
                d_conv=d_conv,
            )
            model = Mambular((num_feature_info, cat_feature_info, {}), num_classes=NUM_CLASSES, config=config)
        elif model_type == "mamb_attention":
            config = DefaultMambAttentionConfig(
                d_model=d_model,
                n_layers=n_layers,
                d_conv=d_conv,
                n_attention_layers=n_attention_layers
            )
            model = MambAttention((num_feature_info, cat_feature_info, {}), num_classes=NUM_CLASSES, config=config)
        else:
            raise ValueError(f"Invalid model_type: {model_type}. Must be 'mambular' or 'mamb_attention'.")
        
        # criterion = nn.CrossEntropyLoss()
        ser_lab_freq = get_labels_frequency(df_train, "diagnostic", "image")

        _labels_name = ser_lab_freq.index.values
        _freq = ser_lab_freq.values
        print(ser_lab_freq)
        _weights = (_freq.sum() / _freq).round(3)

        criterion = nn.CrossEntropyLoss(weight=torch.Tensor(_weights).cuda())
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0.001)
        model, device = data_parallel_model(model, verbose=False)

        best_val_bacc = 0
        epochs_no_improve = 0

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0
            all_preds = []
            all_labels = []
            all_probs = []

            pbar = tqdm(train_loader, desc=f"Trial {trial.number} | Fold {fold + 1} | Epoch {epoch + 1}", leave=False)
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

            train_bacc = balanced_accuracy_score(all_labels, all_preds)
            val_loss, val_acc, val_bacc, val_recall, val_precision, val_f1, val_auc = evaluate(
                model, val_loader, criterion, device, desc=f"Trial {trial.number} | Fold {fold + 1} | Val"
            )

            if val_bacc > best_val_bacc:
                best_val_bacc = val_bacc
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    break

            # Pruning: parar trials não promissores
            trial.report(val_bacc, global_step)
            global_step += 1

            # Verificar se deve prunar
            if trial.should_prune():
                raise optuna.TrialPruned()

        fold_baccs.append(best_val_bacc)

    # Retornar média de BACC nos folds
    return np.mean(fold_baccs)


def main(
    model_name="mambanvidia",
    dataset_name="padufes",
    model_type="mambular",
    best_params_path: str = None,
    k_folds: int = 5,
    seed: int = 42,
    num_epochs: int = 150,
    num_epochs_optuna: int = 10,
    patience: int = 15,
    batch_size: int = 30,
    checkpoint_dir: str = "best-checkpoint",
    results_dir: str = "results",
    n_trials: int = 10,
):

    df_train = pd.read_csv(f"./dataset/{model_name}_{dataset_name}_parsed_with_prob.csv")
    df_test = pd.read_csv(f"./dataset/{model_name}_{dataset_name}_parsed_test_with_prob.csv")

    dict_ = features_setting(dataset_name)
    categorical_features = dict_["categorical_features"]
    numerical_features = dict_["numerical_features"]
    target = dict_["target"]

    X_cv = df_train[numerical_features + categorical_features]
    y_cv = df_train[target]
    X_test = df_test[numerical_features + categorical_features]
    y_test = df_test[target]

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print(f"\n{'=' * 100}")
    print(f"Iniciando Otimização de Hiperparâmetros com Optuna")
    print(f"{'=' * 100}\n")

    # Criar estudo do Optuna
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
        study_name=f"{dataset_name}_mambular_optimization"
    )

    # Executar otimização
    study.optimize(
        lambda trial: objective(
            trial, df_train, df_test, categorical_features, numerical_features, target,
            k_folds, seed, num_epochs_optuna, patience, batch_size, checkpoint_dir, model_type
        ),
        n_trials=n_trials,
        show_progress_bar=True
    )

    print(f"\n{'=' * 100}")
    print("Otimização Concluída!")
    print(f"{'=' * 100}\n")

    print("Melhores hiperparâmetros encontrados:")
    print(f"  lr: {study.best_params['lr']}")
    print(f"  d_model: {study.best_params['d_model']}")
    print(f"  n_layers: {study.best_params['n_layers']}")
    print(f"  d_conv: {study.best_params['d_conv']}")
    print(f"\nMelhor BACC médio: {study.best_value:.4f}")

    # Salvar resultados da otimização
    optuna_results_df = study.trials_dataframe()
    optuna_results_df.to_csv(f"./results/optuna/{dataset_name}_{model_type}_optuna_trials.csv", index=False)
    print(f"\nResultados do Optuna salvos em ./results/{dataset_name}_{model_type}_optuna_trials.csv")

    # Salvar apenas os melhores hiperparâmetros em CSV dedicado
    best_params_df = pd.DataFrame([study.best_params])
    best_params_path = f"./results/optuna/{dataset_name}_{model_name}_{model_type}_best_params.csv"
    best_params_df.to_csv(best_params_path, index=False)
    print(f"Melhores hiperparâmetros salvos em {best_params_path}")

    # Treinar modelo final com melhores hiperparâmetros
    print(f"\n{'=' * 100}")
    print("Treinando modelo final com melhores hiperparâmetros...")
    print(f"{'=' * 100}\n")

    best_lr = study.best_params['lr']
    best_d_model = study.best_params['d_model']
    best_n_layers = study.best_params['n_layers']
    best_d_conv = study.best_params['d_conv']
    best_n_attention_layers = study.best_params.get('n_attention_layers', 1)  # Padrão para 1 se não encontrado

    test_loss = []
    accuracy = []
    balancedAccuracyScore = []
    recall = []
    precision = []
    f1 = []
    auc = []

    for fold in range(0, k_folds):

        print(f"\n{'#' * 100}")
        print(f"FOLD {fold + 1}/{k_folds}")
        print(f"{'#' * 100}\n")

        X_train = X_cv.loc[df_train["folder"] != fold + 1].reset_index(drop=True)
        y_train = y_cv.loc[df_train["folder"] != fold + 1].reset_index(drop=True)
        X_valid = X_cv.loc[df_train["folder"] == fold + 1].reset_index(drop=True)
        y_valid = y_cv.loc[df_train["folder"] == fold + 1].reset_index(drop=True)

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

        train_dataset = TabularDataset(X_train, y_train, numerical_features, categorical_features)
        val_dataset = TabularDataset(X_valid, y_valid, numerical_features, categorical_features)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        NUM_CLASSES = y_cv.nunique()
        print(f"Num. Classes: {NUM_CLASSES}")

        if model_type == "mambular":
            config = DefaultMambularConfig(
                d_model=best_d_model,
                n_layers=best_n_layers,
                d_conv=best_d_conv,
            )
            model = Mambular((num_feature_info, cat_feature_info, {}), num_classes=NUM_CLASSES, config=config)
        elif model_type == "mamb_attention":
            config = DefaultMambAttentionConfig(
                d_model=best_d_model,
                n_layers=best_n_layers,
                d_conv=best_d_conv,
                n_attention_layers=best_n_attention_layers,
            )
            model = MambAttention((num_feature_info, cat_feature_info, {}), num_classes=NUM_CLASSES, config=config)
        else:
            raise ValueError(f"Invalid model_type: {model_type}. Must be 'mambular' or 'mamb_attention'.")

        ser_lab_freq = get_labels_frequency(df_train, "diagnostic", "image")

        _labels_name = ser_lab_freq.index.values
        _freq = ser_lab_freq.values
        print(ser_lab_freq)
        _weights = (_freq.sum() / _freq).round(3)

        criterion = nn.CrossEntropyLoss(weight=torch.Tensor(_weights).cuda())
        optimizer = optim.Adam(model.parameters(), lr=best_lr)
        model, device = data_parallel_model(model)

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

            print(f"\n{'=' * 100}")
            print(f"Fold {fold + 1} | Epoch [{epoch + 1}/{num_epochs}]")
            print(f"TRAIN - Loss: {train_loss:.4f} | BACC: {train_bacc:.4f}")
            print(f"VAL - Loss: {val_loss:.4f} | BACC: {val_bacc:.4f}")

            if val_bacc > best_val_bacc:
                best_val_bacc = val_bacc
                best_epoch = epoch + 1
                epochs_no_improve = 0
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"{dataset_name}_best_model_fold{fold + 1}.pth"))
            else:
                epochs_no_improve += 1
                print(f"Sem melhoria por {epochs_no_improve} época(s) (melhor BACC: {best_val_bacc:.4f})")
                if epochs_no_improve >= patience:
                    print(f"Early stopping: {patience} épocas sem melhoria na BACC de validação")
                    break

        # Teste final com o melhor modelo do fold
        test_dataset = TabularDataset(X_test, y_test, numerical_features, categorical_features)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        model.load_state_dict(torch.load(os.path.join(checkpoint_dir, f"{dataset_name}_best_model_fold{fold + 1}.pth")))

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

        print(f"TEST - Loss: {test_epoch_loss:.4f} | BACC: {test_epoch_bacc:.4f}")
        print(f"{'=' * 100}\n")

        fold_csv_filename = f'./results/{dataset_name}_kfold_metrics.csv'
        fold_results_data = {
            'Fold': fold + 1,
            'Dataset': dataset_name,
            'model_type': model_type,
            '_batch_size': batch_size,
            'lr': best_lr,
            'd_model': best_d_model,
            'n_layers': best_n_layers,
            'd_conv': best_d_conv,
            'n_attention_layers': best_n_attention_layers if model_type == "mamb_attention" else None,
            'Test - loss': test_epoch_loss,
            'Test - Accuracy Score': test_epoch_acc,
            'Test - Balanced Accuracy Score': test_epoch_bacc,
            'Test - Precision Score': test_epoch_recall,
            'Test - Recall Score': test_epoch_precision,
            'Test - F1 Score': test_epoch_f1,
            'Test - AUC Score': test_epoch_auc,
        }
        fold_header = list(fold_results_data.keys())
        save_results_to_csv(fold_csv_filename, fold_results_data, fold_header)

    # Salvar resultados gerais
    general_csv_filename = f'./results/{dataset_name}_results.csv'
    general_results_data = {
        'Dataset': dataset_name,
        'model_type': model_type,
        '_batch_size': batch_size,
        'lr': best_lr,
        'd_model': best_d_model,
        'n_layers': best_n_layers,
        'd_conv': best_d_conv,
        'n_attention_layers': best_n_attention_layers if model_type == "mamb_attention" else None,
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



if __name__ == "__main__":
    args = parse_args()
    best_params_path = args.best_params_path
    if best_params_path is None:
        best_params_path = f"./results/optuna/{args.dataset}_{args.model_name}_{args.model_type}_best_params.csv"
    main(
        model_name=args.model_name,
        dataset_name=args.dataset,
        model_type=args.model_type,
        best_params_path = best_params_path,
        k_folds=args.k_folds,
        seed=args.seed,
        num_epochs=args.num_epochs,
        num_epochs_optuna=args.num_epochs_optuna,
        patience=args.patience,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir,
        results_dir=args.results_dir,
        n_trials = args.n_trials,
    )