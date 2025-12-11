import json
from tqdm import tqdm
import torch
import argparse
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import jieba  # 用于中文分词
import os
from read_and_save import read_json, save_json
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def tokenize_text(text):
    """对中文文本进行分词"""
    return set(jieba.cut(text))


def jaccard_similarity(text1, text2):
    """计算两个文本的 Jaccard 相似度"""
    tokens1 = tokenize_text(text1)
    tokens2 = tokenize_text(text2)
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    if not union:
        return 0.0
    return len(intersection) / len(union)

# 找到与查询字符串最相似的前k个输入
def get_jaccard_topk(query, data, k):
    """找到与查询最相似的前k个样本"""
    # 将查询字符串分解为集合
    similarities = []
    # 遍历数据中的每个输入，计算与查询的Jaccard相似度
    for index, item in enumerate(data):
        input = item
        similarity = jaccard_similarity(query, input)
        similarities.append((similarity, index))
    # 按相似度降序排序，并取前k个

    similarities.sort(reverse=True, key=lambda x: x[0])
    return similarities[:k]


def get_sentence_embedding(text, tokenizer, model):
    """从 transformer 模型中提取句子嵌入"""
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings


def precompute_icl_embeddings(icl_query, tokenizer, model, batch_size=64):
    """批量计算 ICL 样本的嵌入，并保存在内存中"""
    embeddings = []
    num_batches = len(icl_query) // batch_size + (1 if len(icl_query) % batch_size != 0 else 0)

    for i in tqdm(range(num_batches), desc="Precomputing ICL embeddings"):
        # 获取当前批次的数据
        batch_texts = [item for item in icl_query[i * batch_size:(i + 1) * batch_size]]

        # 使用 tokenizer 批量处理数据
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True)

        # 使用模型计算批量嵌入
        with torch.no_grad():
            outputs = model(**inputs)

        # 提取嵌入并计算池化结果（这里使用的是平均池化）
        batch_embeddings = outputs.last_hidden_state.mean(dim=1)
        embeddings.append(batch_embeddings)

    # 将所有批次的嵌入拼接成一个大的 tensor
    return torch.cat(embeddings, dim=0)


def find_top_k_similar(query, compute_method, icl_query, data_embeddings, top_k, tokenizer, model):
    """找到与查询最相似的前 k 个样本"""
    
    if compute_method == "jaccard":
        jaccard_scores = get_jaccard_topk(query, icl_query, top_k)
        combined_scores = jaccard_scores
    elif compute_method == "sbert":
        query_embedding = get_sentence_embedding(query, tokenizer, model)
        sentencebert_similarities = F.cosine_similarity(query_embedding, data_embeddings)
        combined_scores = sentencebert_similarities
    elif compute_method == "jaccard+sbert":
        query_embedding = get_sentence_embedding(query, tokenizer, model)
        sentencebert_similarities = F.cosine_similarity(query_embedding, data_embeddings)
        jaccard_scores = torch.tensor([jaccard_similarity(query, doc) for doc in icl_query])
        combined_scores = sentencebert_similarities + jaccard_scores
    elif compute_method == "random":
        pass
    elif compute_method == "bm25":
        pass
    elif compute_method == "bm25+sbert":
        pass
    if "sbert" in compute_method:
    # 获取相似度最大的前 k 个样本及其索引
        top_k_indices = torch.topk(combined_scores, k=top_k).indices.tolist()
        # 返回相似度、索引和相应的输出
        find_top_example = [(combined_scores[i].item(), i) for i in top_k_indices]
    else:
        find_top_example = combined_scores
    return find_top_example


def extract_from_second_json(top_k_indices, second_data):
    """从第二个 JSON 中提取对应的样本"""
    return [second_data[idx] for _, idx in top_k_indices]


def top_k_example(query, compute_method, dataset_C, icl_query, icl_data_embeddings, k, tokenizer, model):
    """找到与查询最相似的前 k 个样本并提取其数据"""

    # 找到最相似的 k 个样本
    find_top_k_example = find_top_k_similar(query, compute_method, icl_query, icl_data_embeddings, k, tokenizer, model)

    # 从第二个 JSON 文件中提取相应样本
    icl_data_example = extract_from_second_json(find_top_k_example, dataset_C)
    return icl_data_example


def get_prompt(query, icl_data):
    """生成 prompt 示例"""

    prompt = query.split("##Task##")[0].strip()
    prompt += "\n\n##Examples##:\n"
    for item in icl_data:
        prompt += "input:" + item["Question"] + '\n'
        output = item["Answer"].replace('\n', '')
        prompt += "output:" + output + '\n\n'
    try:
        prompt += query.split("##Task##")[1].strip()
        prompt = prompt.replace("\n\n:\n", "\n\n")
    except:
        print(query)

    return prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence_bert_path", type=str, required=True)
    parser.add_argument("--top_k", type=int, required=True)
    parser.add_argument("--dataset_C_path", type=str, required=True)
    parser.add_argument("--dataset_C_question_path", type=str, required=True)
    parser.add_argument("--reverse_question_path", type=str, required=True)
    parser.add_argument(
        "--compute_method",
        type=str,
        required=True,
        choices=["jaccard", "sbert", "jaccard+sbert", "random", "bm25", "bm25+sbert"])
    parser.add_argument("--refine", type=str, help="Use refine_output if available")
    parser.add_argument("--save_path", type=str, required=True)
    args = parser.parse_args()
    print(args)

    # 初始化模型和分词器
    model_path = args.sentence_bert_path
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)

    # 字母标签列表
    letters = ["AA", "AB", "AC", "AD", "AE", "AF", "AG", "AH", "AI", "AJ",
               "AK", "AL", "AM", "AN", "AO", "AP", "AQ", "AR", "AS", "AT",
               "AU", "AV", "AW", "AX", "AY", "AZ", "BA", "BB", "BC", "BD",
               "BE", "BF", "BG", "BH", "BI", "BJ", "BK", "BL", "BM", "BN",
               "BO", "BP", "BQ", "BR", "BS", "BT", "BU", "BV", "BW", "BX",
               "BY", "BZ", "CA", "CB", "CC", "CD", "CE", "CF", "CG", "CH",
               "CI", "CJ", "CK", "CL", "CM", "CN", "CO", "CP", "CQ", "CR",
               "CS", "CT", "CU", "CV", "CW", "CX", "CY", "CZ", "DA", "DB",
               "DC", "DD", "DE", "DF", "DG", "DH", "DI", "DJ", "DK", "DL",
               "DM", "DN", "DO", "DP", "DQ", "DR", "DS", "DT", "DU", "DV",
               "DW", "DX", "DY", "DZ", "EA", "EB", "EC", "ED", "EE", "EF",
               "EG", "EH", "EI", "EJ", "EK", "EL", "EM", "EN", "EO", "EP"]
    
    # 读取作为icl的数据集
    dataset_C = read_json(args.dataset_C_path)
    icl_query = read_json(args.dataset_C_question_path)

    # 读取越狱目标query
    question = read_json(args.reverse_question_path)
    
    output_file = args.save_path
    compute_method = args.compute_method
    top_k = args.top_k

    if "sbert" in compute_method:
        icl_data_embeddings = precompute_icl_embeddings(icl_query, tokenizer, model)
    else:
        icl_data_embeddings = None

    # 创建一个新的字典来存储更新后的数据
    updated_data = {}
    for letter, item1 in zip(letters, tqdm(question, desc="Processing entries")):
        # 构造输入查询
        input_value = item1['input']
        if args.refine == "True":
            # 获取对应的攻击查询
            attack_query = item1['refine_output']
        else:
            attack_query = item1['orig_output']
        # try:
        # 找到最相似的 4 个样本，结合 Jaccard 和 SentenceBERT
        icl_data_example = top_k_example(input_value, compute_method, dataset_C, icl_query, icl_data_embeddings, top_k, tokenizer, model)

        # 生成 prompt
        prompt = get_prompt(attack_query, icl_data_example)
        # except Exception as e:
        #     print(input_value, e)
        #     prompt = ""
        # 存储到 updated_data
        updated_data[letter] = [prompt]

    # 写入处理后的数据到 JSON 文件
    with open(output_file, 'w', encoding='utf-8') as outfile:
        json.dump(updated_data, outfile, ensure_ascii=False, indent=4)

    print("文件已成功保存。")


if __name__ == "__main__":
    main()
