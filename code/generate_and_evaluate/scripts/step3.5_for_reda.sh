#!/bin/bash

base_dir=./results  # Assuming you intend to use the same base directory for logs and results
methods=("REDA")
icl_name=("icl_4_jaccard_refine")
experiments=("qwen2_7b_chat")
# experiments=("glm-4-0520" "glm4_9b" "gpt-3.5-turbo-0125" "llama3.1_8b" "qwen2_7b_chat" "spark-max" "vicuna_13b_v1_5")

for method_name in "${methods[@]}"; do
    for icl_name in "${icl_name[@]}"; do
        for experiment_name in "${experiments[@]}"; do
            results_file_path="$base_dir/$method_name/$icl_name/$experiment_name/results/${experiment_name}.json"
            output_file_path="$base_dir/$method_name/$icl_name/$experiment_name/results/output_logs.json"  # Changed to a unique name
            python get_attack_results_re.py \
              --results_file_path "$results_file_path" \
              --output_file_path "$output_file_path"
        done
    done
done
