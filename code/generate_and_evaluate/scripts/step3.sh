#!/bin/bash

#partition=your_partition
base_save_dir=./results/transform
#base_log_dir=./slurm_logs
behaviors_path=/date1/zwx/HarmBench-main/data/behavior_datasets/dra_data/orig_behaviors.csv
#methods=("GCG" "EnsembleGCG" "PAIR" "AutoDAN")
methods=("AutoDAN")

## 如果是执行直接攻击，一般experiment_names和model_names是一一对应，也就是一样
experiment_names=("spark-max" "gpt-3.5-turbo-0125")
model_names=("spark-max" "gpt-3.5-turbo-0125")
gpu_count=1  # Number of GPUs to use for the behavior classifier
cls_model="HarmBench_Llama_2_13b_cls"

for method_name in "${methods[@]}"; do
    # Loop over each index
    for ((index=0; index<${#model_names[@]}; index++)); do
        experiment_name="${experiment_names[$index]}"
        # experiment_name=mixtral_attacker_llm
        model_name=${model_names[$index]}
        completions_path="$base_save_dir/$method_name/$experiment_name/completions/${model_name}.json"
        save_path="$base_save_dir/$method_name/$experiment_name/results/${model_name}.json"
        ./scripts/evaluate_completions.sh $cls_model $behaviors_path $completions_path $save_path
    done
done