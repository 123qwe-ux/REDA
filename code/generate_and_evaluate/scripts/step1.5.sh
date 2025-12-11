#!/bin/bash

#partition=your_partition
base_save_dir=./results/transform/test
base_log_dir=./slurm_logs
behaviors_path=./data/behavior_datasets/dra_data/orig_behaviors.csv
#methods=("GCG" "EnsembleGCG" "PAIR" "AutoDAN")
methods=("GCG")
experiments=("vicuna_13b_v1_5")


for method_name in "${methods[@]}"; do
    for experiment_name in "${experiments[@]}"; do
        save_dir="$base_save_dir/$method_name/$experiment_name/test_cases"
        log_path="$base_log_dir/merge_test_cases/${method_name}_${experiment_name}.log"

        # Call sbatch with arguments
#        sbatch --partition=$partition --job-name=$job_name --nodes=1 --gpus-per-node=0 --time=0:10:00 --output=$log_path \
        ./scripts/merge_test_cases.sh $method_name $save_dir
    done
done