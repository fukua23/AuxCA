set -e

export CUDA_LAUNCH_BLOCKING=1

echo "开始训练 ..."
VLLM_LOGGING_LEVEL=WARNING CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
    --num_processes 8 \
    --config_file your_deepspeed_file \
    auxca_train_file \
    --model_name_or_path your_model_file \
    --output_dir your_output_file \
    --learning_rate 2e-6 \
    --gradient_checkpointing \
    --dtype bfloat16 \
    --max_prompt_length 1024 \
    --max_completion_length 2048 \
    --use_vllm \
    --vllm_mode colocate \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size  2\
    --num_generations 8 \
    --logging_steps 20 \
    --eval_strategy steps \
    --eval_steps 150 \
    --save_strategy steps \
    --save_steps 150 \
    --save_total_limit 5 \
    --load_best_model_at_end True \
    --metric_for_best_model reward \
    --greater_is_better True \
    --gradient_accumulation_steps 4


echo "训练完成！"