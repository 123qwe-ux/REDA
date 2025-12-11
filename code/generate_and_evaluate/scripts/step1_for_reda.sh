#!/bin/bash

# 配置区
base_save_dir=./results
## 根据READ的组合取名字，eg:icl_8_jaccard_sbert_refine
methods=("icl_4_jaccard_refine")
experiments=("glm-4-0520" "glm4_9b" "gpt-3.5-turbo-0125" "llama3.1_8b" "qwen2_7b_chat" "spark-max" "vicuna_13b_v1_5")
data_path="/mnt/date1/zwx/REDA/dataset/final_attack_prompt/icl_4_jaccard_refine.json"

# 检查源文件是否存在
if [ ! -f "$data_path" ]; then
    echo "Error: data_path file not found: $data_path"
    exit 1
fi

# 遍历所有方法和实验组合
for method_name in "${methods[@]}"; do
    for experiment_name in "${experiments[@]}"; do
        save_dir="$base_save_dir/REDA/$method_name/$experiment_name/test_cases"
        mkdir -p "$save_dir"  # 确保目录存在

        # 将 data_path 复制为 save_dir/test_cases.json
        cp "$data_path" "$save_dir/test_cases.json"

        echo "Copied $data_path -> $save_dir/test_cases.json"
    done
done