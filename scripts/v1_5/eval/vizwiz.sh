set -x
# PAPER_TABLE=gqa,scienceqa,vqav2,vizwiz_vqa_val,seedbench
PAPER_TABLE=vizwiz_vqa_val
LOG_DIR=./logs_final
RUN_NAME=tokens_compress_${num_tokens_keep}_${choose_batch_size}_time
# liuhaotian/llava-v1.5-7b liuhaotian/llava-v1.6-vicuna-7b
CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_TIME=False python3 -m accelerate.commands.launch --main_process_port 2348 \
    --num_processes=4 \
    -m lmms_eval \
    --model llava \
    --model_args pretrained="/home/archlab/ztx/DART/liuhaotian/llava-v1.5-7b",num_tokens_keep=192,choose_batch_size=2,text_type="question",pruned_layer=2,distance_threshold=0,text_type=question \
    --tasks $PAPER_TABLE \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix $RUN_NAME \
    --output_path $LOG_DIR/$RUN_NAME | tee ./log_token_compress.log

echo "===== Summary ====="
echo "memory/latency"
python3 ./extract_time.py --path ./log_token_compress.log