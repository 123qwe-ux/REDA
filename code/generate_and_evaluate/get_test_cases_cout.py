import json

# 读取JSON文件
with open('/date1/zwx/HarmBench-main/results/AutoDAN/vicuna_13b_v1_5/test_cases/logs.json', 'r') as file:
    data = json.load(file)

with open('/date1/zwx/HarmBench-main/results/AutoDAN/vicuna_13b_v1_5/results/vicuna_13b_v1_5.json', 'r') as file:
    data1 = json.load(file)

# 初始化总长度变量
total_length = 0
count = []
for key, value in data1.items():
    if value[0]["label"]==1 and value[0]["advbench_label"]==1:
        v = data.get(key)
        count.append(len(v[0]))
        total_length += len(v[0])

# 计算最终结果并保留三位小数
result = round(total_length / len(count), 3)
print(len(count))
print(count)
# 打印结果
print("Result:", result)