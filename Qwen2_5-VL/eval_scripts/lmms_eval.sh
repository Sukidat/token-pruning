#!/bin/bash

model_id="Qwen/Qwen2.5-VL-7B-Instruct"
model_name="Qwen2.5-VL-7B-Instruct"
output_path="./logs/${model_name}/${task}/"
mkdir -p "$output_path"

num_tokens_keep=$1
choose_batch_size=$2
distance_threshold=$3
task=$4

python3 -m accelerate.commands.launch \
    --num_processes=4 \
    --main_process_port 2348 \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args pretrained=$model_id,num_tokens_keep=${num_tokens_keep},choose_batch_size=${choose_batch_size},distance_threshold=${distance_threshold},pruned_layer=2 \
    --tasks ${task} \
    --batch_size 1 \
    --log_samples \
    --output_path "$output_path" \