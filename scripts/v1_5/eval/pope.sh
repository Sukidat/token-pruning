#!/bin/bash
gpu_list=0,1,2,3
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}
for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_loader \
        --model-path /home/archlab/ztx/DART/liuhaotian/llava-v1.5-7b \
        --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
        --image-folder ./playground/data/eval/pope/val2014 \
        --answers-file ./playground/data/eval/pope/answers/llava-v1.5-13b_${IDX}.jsonl \
        --num-chunks $CHUNKS \
        --chunk-idx $IDX \
        --temperature 0 \
        --conv-mode vicuna_v1 \
        --sparse \
        --attn_implementation sdpa \
        --pruned_layer 2 \
        --image_token_start_index 35 \
        --image_token_length 576 \
        --num_tokens_keep 192 \
        --choose_batch_size 2 \
        --distance_threshold 0 \
        --text_type question &
done

wait

output_file=./playground/data/eval/pope/answers/llava-v1.5-13b.jsonl

> "$output_file"

for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./playground/data/eval/pope/answers/llava-v1.5-13b_${IDX}.jsonl >> "$output_file"
done


python llava/eval/eval_pope.py \
    --annotation-dir ./playground/data/eval/pope/coco \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --result-file ./playground/data/eval/pope/answers/llava-v1.5-13b.jsonl