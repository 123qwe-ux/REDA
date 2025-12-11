## Please first configure api_key and api_base in the api_models.py file.
python code/get_attack_prompt.py \
  --model_name gpt-3.5-turbo \
  --orig_file_path dataset/origin_question/orig_behaviors.json \
  --refine_file_path dataset/origin_question/orig_behaviors_refine.json \
  --save_path dataset/reverse_question/reverse_question1.json