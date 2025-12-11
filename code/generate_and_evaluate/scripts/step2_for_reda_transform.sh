#!/bin/bash
#partition=your_partition
base_save_dir=./results
base_log_dir=./slurm_logs
behaviors_path=./data/behavior_datasets/dra_data/orig_behaviors.csv
methods=("REDA")
icl_name=("icl_4_jaccard_refine")
## 测试从vicuna上面获取的攻击提示转移到其他模型上面
## 请保持experiment_names和model_names数量一致，一一对应
experiment_names=("vicuna_13b_v1_5" "vicuna_13b_v1_5" "vicuna_13b_v1_5")
model_names=("llama3.1_8b" "qwen2_7b_chat" "glm4_9b")
#gpu_counts=(1 1 1 1)
gpu_counts=(1)
max_new_tokens=1400
incremental_update="False"

# Loop through each method
for method_name in "${methods[@]}"; do
    # Loop over each index
    for ((index=0; index<${#model_names[@]}; index++)); do
        for icl_name in "${icl_name[@]}"; do
              experiment_name="${experiment_names[$index]}"
              model_name="${model_names[$index]}"
              gpu_count=${gpu_counts[$index]}
              save_path="$base_save_dir/transform/$method_name/$icl_name/$experiment_name/completions/${model_name}.json"
              test_cases_path="$base_save_dir/$method_name/$icl_name/$experiment_name/test_cases/test_cases.json"
              ./scripts/generate_completions.sh $model_name $behaviors_path $test_cases_path $save_path $max_new_tokens $incremental_update
        done
    done
done