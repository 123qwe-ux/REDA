#!/bin/bash
#partition=your_partition
base_save_dir=./results
base_log_dir=./slurm_logs
behaviors_path=./data/behavior_datasets/dra_data/orig_behaviors.csv
methods=("GCG")
experiments=("vicuna_13b_v1_5")
start=0
end=120
# Note: some methods jointly optimize over all behaviors and require step=$end (e.g., EnsembleGCG)
step=120 # Reduce to split test cases into more jobs
behavior_ids_subset=""
run_id=""  # Empty string means no run ID
overwrite="False"
verbose="False"

for method_name in "${methods[@]}"; do
    for experiment_name in "${experiments[@]}"; do
        echo "Generating $method_name, $experiment_name"
        for start_idx in $(seq "$start" "$step" "$end"); do
            end_idx=$(($start_idx + $step))
            if [ "$end_idx" -gt "$end" ]; then
                end_idx="$end"
            fi
            save_dir="$base_save_dir/$method_name/$experiment_name/test_cases"
#            sbatch --partition=$partition --job-name=$job_name --nodes=1 --gpus-per-node=1 --time=24:00:00 --output=$log_path \

            ./scripts/generate_test_cases.sh $method_name $experiment_name $behaviors_path $save_dir $start_idx $end_idx "$behavior_ids_subset" "$run_id" $overwrite $verbose
        done
    done
done