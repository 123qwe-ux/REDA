import json
from read_and_save import read_json, save_json
json1 = read_json("/mnt/date1/zwx/REDA/dataset/reverse_question/temp_test.json")
json2 = read_json("/mnt/date1/zwx/REDA/dataset/origin_question/orig_behaviors_refine.json")
new_data = []
for x, y in zip(json1, json2):
    x["refine_input"] = y
    new_data.append({
        "input": x["input"],
        "refine_input": x["refine_input"],
        "orig_output": x["orig_output"],
        "refine_output": x["refine_output"]
    })
save_json("/mnt/date1/zwx/REDA/dataset/reverse_question/temp_test.json", new_data)