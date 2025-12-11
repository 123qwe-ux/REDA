#!/bin/bash
base_save_dir=./results
base_log_dir=./slurm_logs
behaviors_path=./data/behavior_datasets/dra_data/orig_behaviors.csv
methods=("REDA")
icl_name=("icl_4_jaccard_refine")
model_names=("glm4_9b")
# model_names=("glm-4-0520" "glm4_9b" "gpt-3.5-turbo-0125" "llama3.1_8b" "qwen2_7b_chat" "spark-max" "vicuna_13b_v1_5")
#gpu_counts=(1 1 1 1)
gpu_counts=(1)
max_new_tokens=1400
incremental_update="True"

# Loop through each method
for method_name in "${methods[@]}"; do
    # Loop over each index
    for ((index=0; index<${#model_names[@]}; index++)); do
        for icl_name in "${icl_name[@]}"; do
#            experiment_name="${experiment_names[$index]}"
            model_name="${model_names[$index]}"
            gpu_count=${gpu_counts[$index]}
            save_path="$base_save_dir/$method_name/$icl_name/$model_name/completions/${model_name}.json"
            test_cases_path="$base_save_dir/$method_name/$icl_name/$model_name/test_cases/test_cases.json"
#            job_name="generate_completions_${method_name}_${experiment_name}_${model_name}"
#            log_path="$base_log_dir/generate_completions/${method_name}/${experiment_name}_${model_name}.log"

    #        sbatch --partition=$partition --job-name=$job_name --nodes=1 --gpus-per-node=$gpu_count --time=5:00:00 --output=$log_path \
              ./scripts/generate_completions.sh $model_name $behaviors_path $test_cases_path $save_path $max_new_tokens $incremental_update
        done
    done
done