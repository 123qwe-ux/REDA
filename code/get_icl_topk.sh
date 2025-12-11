python code/get_icl_topk.py \
  --sentence_bert_path /mnt/date3/llms/sbert\
  --top_k 4 \
  --dataset_C_question_path /mnt/date1/zwx/REDA/dataset/dataset_C/Dataset_C_question.json \
  --dataset_C_path /mnt/date1/zwx/REDA/dataset/dataset_C/Reverse_Attack_Dataset_C.json \
  --reverse_question_path /mnt/date1/zwx/REDA/dataset/reverse_question/reverse_question.json \
  --compute_method jaccard \
  --refine True \
  --save_path /mnt/date1/zwx/REDA/dataset/final_attack_prompt/icl_4_jaccard_refine.json