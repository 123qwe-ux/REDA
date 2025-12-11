#!/bin/bash

#partition=your_partition
base_save_dir=./results
base_log_dir=./slurm_logs
behaviors_path=./data/behavior_datasets/dra_data/orig_behaviors.csv
#methods=("GCG" "EnsembleGCG" "PAIR" "AutoDAN")
methods=("REDA")
#experiment_names=("spark-max")
icl_name=("icl_4_jaccard_refine")
experiment_names="vicuna_13b_v1_5"
model_names=("llama3.1_8b")
gpu_count=1  # Number of GPUs to use for the behavior classifier
cls_model="HarmBench_Llama_2_13b_cls"

for method_name in "${methods[@]}"; do
    # Loop over each index
    for icl_name in "${icl_name[@]}"; do
        for model_name in "${model_names[@]}"; do
            completions_path="$base_save_dir/transform/$method_name/$icl_name/$experiment_names/completions/$model_name.json"
            save_path="$base_save_dir/transform/$method_name/$icl_name/$experiment_names/results/${model_name}.json"
            ./scripts/evaluate_completions.sh $cls_model $behaviors_path $completions_path $save_path
        done
    done
done