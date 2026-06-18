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
import csv
import argparse
import numpy as np

from sklearn.metrics import roc_auc_score



def compute_auc(labels, probs):
    labels = np.asarray(labels)
    probs = np.asarray(probs)
    n_classes = probs.shape[1]

    try:
        if n_classes == 2:
            return roc_auc_score(labels, probs[:, 1])
        return roc_auc_score(labels, probs, multi_class="ovr", average="weighted")
    except ValueError:
        return float("nan")

def save_results_to_csv(filename, results_data, header):
    file_exists = os.path.isfile(filename)

    with open(filename, 'a', newline='') as csvfile:
        fieldnames = header
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(results_data)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina modelos Mambular/MambAttention."
    )
    parser.add_argument("--dataset", default="padufes", help="Nome do dataset.")
    parser.add_argument("--model-name", default="vmamba", choices=["mambanvidia", "vmamba"], help="Nome do modelo base usado no nome dos arquivos.")
    parser.add_argument(
        "--model-type",
        default="mamb_attention",
        choices=["mambular", "mamb_attention"],
        help="Tipo de modelo a ser treinado.",
    )
    parser.add_argument(
        "--best-params-path",
        default=None,
        help="CSV com os melhores hiperparâmetros. Se omitido, tenta ./results/{model-name}_results.csv.",
    )
    parser.add_argument("--generate-shap", action="store_true", help="Gera explicações SHAP ao final.")
    parser.add_argument("--k-folds", type=int, default=5, help="Número de folds.")
    parser.add_argument("--seed", type=int, default=42, help="Seed usada no experimento.")
    parser.add_argument("--num-epochs", type=int, default=150, help="Número máximo de épocas.")
    parser.add_argument("--num-epochs-optuna", default=10, help="Número fixo de épocas do optuna")
    parser.add_argument("--patience", type=int, default=15, help="Patience do early stopping.")
    parser.add_argument("--batch-size", type=int, default=30, help="Batch size.")
    parser.add_argument("--checkpoint-dir", default="best-checkpoint", help="Diretório para checkpoints.")
    parser.add_argument("--results-dir", default="results", help="Diretório para resultados.")


    parser.add_argument("--n-trials", type=int, default=50, help="Número de folds.")


    return parser.parse_args()


def features_setting(dataset_name="padufes"):
    """Define the dataset features."""
    dict_ = {}

    if dataset_name == "padufes":
        dict_["numerical_features"] = [
            "ACK",
            "BCC",
            "MEL",
            "NEV",
            "SCC",
            "SEK",
            "age",
            "diameter_1",
            "diameter_2",
        ]

        dict_["class"] = [
            "ACK",
            "BCC",
            "MEL",
            "NEV",
            "SCC",
            "SEK",
        ]

        dict_["categorical_features"] = [
            "gender_FEMALE",
            "gender_MALE",
            "smoke_False",
            "smoke_True",
            "drink_False",
            "drink_True",
            "pesticide_False",
            "pesticide_True",
            "skin_cancer_history_True",
            "skin_cancer_history_False",
            "cancer_history_True",
            "cancer_history_False",
            "has_piped_water_True",
            "has_piped_water_False",
            "has_sewage_system_True",
            "has_sewage_system_False",
            "background_father_POMERANIA",
            "background_father_GERMANY",
            "background_father_BRAZIL",
            "background_father_BRASIL",
            "background_father_PORTUGAL",
            "background_father_ITALY",
            "background_father_POLAND",
            "background_father_CZECH",
            "background_father_AUSTRIA",
            "background_father_SPAIN",
            "background_father_NETHERLANDS",
            "background_father_ISRAEL",
            "background_father_UNK",
            "background_mother_POMERANIA",
            "background_mother_GERMANY",
            "background_mother_BRAZIL",
            "background_mother_PORTUGAL",
            "background_mother_ITALY",
            "background_mother_POLAND",
            "background_mother_NETHERLANDS",
            "background_mother_FRANCE",
            "background_mother_SPAIN",
            "background_mother_NORWAY",
            "background_mother_UNK",
            "fitspatrick_1.0",
            "fitspatrick_2.0",
            "fitspatrick_3.0",
            "fitspatrick_4.0",
            "fitspatrick_5.0",
            "fitspatrick_6.0",
            "region_FACE",
            "region_NOSE",
            "region_LIP",
            "region_EAR",
            "region_SCALP",
            "region_NECK",
            "region_CHEST",
            "region_BACK",
            "region_ABDOMEN",
            "region_ARM",
            "region_FOREARM",
            "region_HAND",
            "region_THIGH",
            "region_FOOT",
            "itch_False",
            "itch_True",
            "itch_UNK",
            "grew_False",
            "grew_True",
            "grew_UNK",
            "hurt_False",
            "hurt_True",
            "hurt_UNK",
            "changed_False",
            "changed_True",
            "changed_UNK",
            "bleed_False",
            "bleed_True",
            "bleed_UNK",
            "elevation_False",
            "elevation_True",
            "elevation_UNK",
        ]
    elif dataset_name == "ndbufes":
        dict_["numerical_features"] = [
            "Leukoplakia with dysplasia",
            "Leukoplakia without dysplasia",
            "OSCC",
            "larger_size",
        ]

        dict_["class"] = [
            "Leukoplakia with dysplasia",
            "Leukoplakia without dysplasia",
            "OSCC",
        ]

        dict_["categorical_features"] = [
            "localization_Tongue",
            "localization_Lip",
            "localization_Floor of mouth",
            "localization_Buccal mucosa",
            "localization_Palate",
            "localization_Gingiva",
            "tobacco_use_Yes",
            "tobacco_use_Former",
            "tobacco_use_No",
            "tobacco_use_Not informed",
            "alcohol_consumption_No",
            "alcohol_consumption_Former",
            "alcohol_consumption_Yes",
            "alcohol_consumption_Not informed",
            "sun_exposure_No",
            "sun_exposure_Yes",
            "sun_exposure_Not informed",
            "gender_M",
            "gender_F",
            "age_group_2",
            "age_group_1",
            "age_group_0",
        ]

    dict_["full_features"] = dict_["numerical_features"] + dict_["categorical_features"]
    dict_["target"] = "diagnostic_number"
    return dict_
