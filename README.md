## 🛠 Preparation
### LLaVA
1. Clone this repository.

```bash
git clone https://github.com/ZichenWen1/TokenPruning
cd TokenPruning
```

2. Environment Setup and Preparation

```Shell
 conda create -n TokenPruning python=3.10 -y
 conda activate TokenPruning
 pip install -e .
 pip install flash-attn --no-build-isolation
 
 cd lmms-eval
 pip install -e .
```

3. Download Multimodal Benchmark

Please follow the detailed instruction in [LLaVA-Evaluation](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md).

### Qwen2-VL
```bash
 conda create -n TokenPruning_Qwen2VL python=3.10 -y
 conda activate TokenPruning_Qwen2VL
 cd Qwen2-VL/transformers && pip install -e .
 pip install accelerate qwen-vl-utils[decord]
 pip install flash-attn --no-build-isolation
 cd ../../lmms-eval && pip install -e .
```

### Qwen2.5-VL
```bash
pip install -U transformers==4.55.4
```


## 🎯 Usage
### LLaVA
### 📖 Script Templates
```shell
bash scripts/v1_5/eval/[Benchmark].sh
```

### 🐝 Examples
```Shell
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/v1_5/eval/gqa.sh
```

```Shell
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/v1_5/eval/pope.sh
```

```Shell
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/v1_5/eval/mme.sh
```

### Qwen2-VL
### 🐝 Examples
```bash
cd Qwen2-VL
bash eval_scripts/lmms_eval.sh True [Reduction_Ratio]
```

### Qwen2.5-VL
### 🐝 Examples
```bash
cd Qwen2_5-VL
bash eval_scripts/lmms_eval.sh True [Reduction_Ratio]
```


## 🔑 License

This project is released under the [Apache 2.0 license](LICENSE).


## 👍 Acknowledgment
We extend our gratitude to the open-source efforts of LLaVA, Qwen2.5-VL, DART, SparseVLM, and lmms-eval.
