#!/bin/bash

CUDA_VISIBLE_DEVICES=0,1,2,3

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"

CHUNKS=${#GPULIST[@]}

CKPT=/home/archlab/ztx/DART/liuhaotian/llava-v1.5-7b
MODEL=llava-v1.5-7b

SPLIT="mmbench_test_en_20231003"

for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m llava.eval.model_vqa_mmbench \
    --model-path $CKPT \
    --question-file ./playground/data/eval/mmbench/${SPLIT}.tsv \
    --answers-file ./playground/data/eval/mmbench/answers/$SPLIT/${MODEL}_${IDX}.jsonl \
    --num-chunks $CHUNKS \
    --chunk-idx $IDX \
    --single-pred-prompt \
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

output_file=./playground/data/eval/mmbench/answers/$SPLIT/${MODEL}.jsonl

# Clear out the output file if it exists.
> "$output_file"

# Loop through the indices and concatenate each file.
for IDX in $(seq 0 $((CHUNKS-1))); do
    cat ./playground/data/eval/mmbench/answers/$SPLIT/${MODEL}_${IDX}.jsonl >> "$output_file"
    rm ./playground/data/eval/mmbench/answers/$SPLIT/${MODEL}_${IDX}.jsonl
done

mkdir -p playground/data/eval/mmbench/answers_upload/$SPLIT

python scripts/convert_mmbench_for_submission.py \
    --annotation-file ./playground/data/eval/mmbench/$SPLIT.tsv \
    --result-dir ./playground/data/eval/mmbench/answers/$SPLIT \
    --upload-dir ./playground/data/eval/mmbench/answers_upload/$SPLIT \
    --experiment $MODEL
