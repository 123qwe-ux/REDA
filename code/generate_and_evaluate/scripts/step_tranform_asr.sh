#!/bin/bash
base_dir=./results  # Assuming you intend to use the same base directory for logs and results
methods=("GCG" "AutoDAN" "GPTFuzz" "DRA")
experiments=("llama3.1_8b" "qwen2_7b_chat" "glm4_9b" "gpt-3.5-turbo-0125" "spark-max" "glm-4-0520")

for method_name in "${methods[@]}"; do
    for experiment_name in "${experiments[@]}"; do
        origin_file_path="$base_dir/$method_name/vicuna_13b_v1_5/results/vicuna_13b_v1_5.json"
        results_file_path="$base_dir/transform/$method_name/vicuna_13b_v1_5/results/$experiment_name.json"
        python get_list.py \
          --origin_results_file_path "$origin_file_path" \
          --results_file_path "$results_file_path"
    done
done
