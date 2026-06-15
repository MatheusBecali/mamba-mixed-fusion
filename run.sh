#!/bin/bash

model_names=("mambanvidia" "vmamba") # "mambanvidia"
model_types=("mambular" "mamb_attention") # "mambular"
datasets=("padufes" "ndbufes")  #  "padufes" "ndbufes"

for dataset in "${datasets[@]}"; do
    for model_name in "${model_names[@]}"; do
        for model_type in "${model_types[@]}"; do

                echo ">>> Running: dataset=$dataset  model_name=$model_name  classimodel_type=$model_type "
                python src/main.py --dataset "$dataset" --model-name "$model_name" --model-type "$model_type" --generate-shap --num-epochs 150 --batch-size 30

        done
    done
done