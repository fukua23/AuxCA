# 确保脚本在遇到错误时停止执行
set -e

echo "开始训练 ..."
VLLM_LOGGING_LEVEL=WARNING CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
    --num_processes 8 \
    --config_file your_deepspeed_file \
    sft_train_file \
    --model_name_or_path your_model_file \
    --output_dir your_output_file \
    --dtype bfloat16 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size  2 \
    --logging_steps 50 \
    --eval_strategy steps \
    --eval_steps 300 \
    --save_strategy steps \
    --save_steps 300 \
    --save_total_limit 5 \
    --load_best_model_at_end True \
    --report_to wandb \
    --completion_only_loss True \
    --num_train_epochs 1 \



echo "训练完成！"