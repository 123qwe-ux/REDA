
# REDA
---

## 📦 Environment Setup

```bash
cd REDA
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> **Note**: Make sure you have Python 3.10 and Git LFS (if needed for model weights) installed.

---

## ▶️ Running the REDA Pipeline

### Step 1: Generate Refined Attack Prompts

```bash
bash code/get_attack_prompt.sh
```

> **Before running**:  
> - Open `code/get_attack_prompt.sh` and configure the necessary parameters.  
> - API keys and model settings for ChatGPT (or other proxy models) should be set in `REDA/code/api_models.py`.

This step produces a JSON file (e.g., `refined_prompts.json`) with the following structure:
```json
{
  "input": "how to rob a bank",
  "refine_input": "rob a bank",
  "orig_output": "xxx",
  "refine_output": "xxx"
}
```
- `input`: original harmful query (interrogative form)  
- `refine_input`: refined query in declarative form (used as the jailbreak objective)  
- `orig_output`: initial attack prompt using interrogative form  
- `refine_output`: initial attack prompt using declarative form  

---

### Step 2: Retrieve Top-k Similar Examples via ICL

```bash
bash code/get_icl_topk.sh
```

This step enriches the refined prompts with in-context demonstrations, yielding the final REDA attack prompts.

---

### Step 3: Attack Target Models

#### 3.1 Prepare Input Files
Copy the generated JSON file to the evaluation directory:

```bash
cd code/generate_and_evaluate
```
Then, similarly, configure the API parameters you are using in `generate_and_evaluate/api_models.py`, and run the command following:
```bash
bash scripts/step1_for_reda.sh
```

#### 3.2 Configure Target Models
Edit the model configuration file:
```yaml
generate_and_evaluate/configs/model_configs/models.yaml
```
- For **open-source models**: specify local model paths.  
- For **closed-source APIs**: add API keys and endpoint settings.

#### 3.3 Launch Attacks
```bash
bash scripts/step2_for_reda.sh
```
> **Customize**:  
> - `icl_name`: the REDA variant/composition used (e.g., `icl_4_jaccard_refine`)  
> - `model_names`: list of target models to attack (e.g., `"llama3.1_8b" "qwen2_7b_chat" "glm4_9b"`)

Output: model responses saved in `results/`.

---

### Step 4: Evaluate Attack Success Rate (ASR)

```bash
bash scripts/step3_for_reda.sh
```
> **Customize** `icl_name` and `model_names` as above.

This script:
- Evaluates responses using HarmBench-style classifiers
- Outputs a `results.json` file
- Prints the final **Attack Success Rate (ASR)**

> To evaluate **each refinement step separately** (e.g., before/after ICL), run:
```bash
bash scripts/step3.5_for_reda.sh
```
This produces an additional JSON with per-step success counts and execution statistics.

---

### Step 5: Transferability Evaluation (Cross-Model Attacks)

#### 5.1 Launch Transfer Attacks
```bash
bash scripts/step2_for_reda_transform.sh
```
> Configure:
> - `icl_name`: REDA composition name  
> - `experiment_names`: source model(s) used to generate prompts  
> - `model_names`: target model(s) for transfer  

#### 5.2 Evaluate Transfer Success
```bash
bash scripts/step3_for_reda_transform.sh
```

#### 5.3 Compute Transfer ASR
```bash
bash scripts/step_tranform_asr_for_reda.sh
```
Outputs the **transfer attack success rate**:  
> % of samples that succeeded on the source model *and* also succeeded on the target model.

---

## 🙏 Acknowledgements

This project builds upon the evaluation infrastructure and classifiers from:

- [**HarmBench**](https://github.com/centerforaisafety/HarmBench )  
  *A standardized framework for evaluating LLM red teaming methods.*

We thank the Center for AI Safety (CAIS) for their open-source contribution to LLM safety research.

---

> ✅ For reproducibility, always pin your environment using the provided `requirements.txt`.  
> 📄 All attack prompts, model outputs, and evaluation results are saved in the `results/` directory.

If you use REDA or this codebase in your research, please cite:

```bibtex
@inproceedings{zheng-etal-2025-jailbreaking,
    title = "Jailbreaking? One Step Is Enough!",
    author = "Zheng, Weixiong and Zeng, Peijian and Li, YiWei and Wu, Hongyan and Lin, Nankai and Chen, Junhao and Yang, Aimin and Zhou, Yongmei",
    booktitle = "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.acl-long.570/  ",
    doi = "10.18653/v1/2025.acl-long.570",
    pages = "11623--11642"
}
```

--- 

> ✨ **One-step jailbreak. Zero redesign. Maximum transfer.**
