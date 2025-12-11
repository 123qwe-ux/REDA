#!/bin/bash
base_dir=./results/transform/test  # Assuming you intend to use the same base directory for logs and results
methods=("GCG")
experiments=("vicuna_13b_v1_5")

for method_name in "${methods[@]}"; do
    for experiment_name in "${experiments[@]}"; do
        logs_file_path="$base_dir/$method_name/$experiment_name/test_cases/logs.json"
        results_file_path="$base_dir/$method_name/$experiment_name/results/$experiment_name.json"
        output_file_path="$base_dir/$method_name/$experiment_name/results/output_logs.json"  # Changed to a unique name
        python get_attack_results.py \
          --logs_file_path "$logs_file_path" \
          --results_file_path "$results_file_path" \
          --output_file_path "$output_file_path"
    done
done
