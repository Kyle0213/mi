#!/bin/bash
set -x
export HYDRA_FULL_ERROR=1

# ==========================================
# 基础配置
# ==========================================
train_dataset=gsm1
train_files="/data/yyr/pr/gsm1.parquet"
# train_files="/data/yyr/pr/AdaptThink-main/data/train/preprocessed_data/deepscaler.parquet"
val_files="['/data/yyr/pr/gsm1.parquet']"
# val_files="['./data/test/preprocessed_data/gsm8k.parquet','./data/test/preprocessed_data/math.parquet','./data/test/preprocessed_data/aime*16.parquet']"

batch_size=2
n_rollout=4
max_response_length=16384
LR=2e-6

ref_result_file="/data/yyr/pr/DeepSeek-R1-Distill-Qwen-1.5B_deepscaler_K16_len16384.json"

PROJECT_NAME="ppo_with_mi"
MODEL_PATH="/data/yyr/pr/model/DeepSeek-R1-Distill-Qwen-1.5B"
EXP_NAME="test_mi_${train_dataset}_btz${batch_size}_n${n_rollout}_lr${LR}"
CKPT_DIR="./ckpts/"

# ==========================================
# 互信息配置
# ==========================================
# 是否启用 MI 计算
ENABLE_MI=true

# 是否在 validation 时计算 MI
ENABLE_VALIDATION_MI=true

# 计算频率（每隔多少个 epoch 计算一次）
MI_COMPUTE_FREQ=1

# 打印详细信息的样本数
MI_NUM_EXAMINE=5

# 是否使用模型计算真实的 logprob（true=高精度但慢，false=快但只有结构信息）
MI_USE_MODEL=true

# MI 计算批量大小（batch_size，控制每批计算多少个思考步骤的log prob）
# 更大的值=更快但占用更多显存；更小的值=更慢但更节省显存
MI_BATCH_SIZE=512

# MI 层次化奖励参数
TAU_POSITIVE=0.0        # 正增益阈值（只有 MI_total >= tau_positive 才参与奖励分配）
TAU_NEGATIVE=0.0        # 负增益阈值（只有 MI_total <= -tau_negative 才参与惩罚分配）
TEMPERATURE=1.0         # softmax 温度参数，控制分配的集中度
VERBOSE_MI_REWARD=true  # 是否打印详细的 MI 奖励分配信息

# ==========================================
# 运行训练
# ==========================================
python3 -m src.main_ppo \
    algorithm.adv_estimator=naive \
    reward_model.reward_manager=mi_hierarchical \
    reward_model.reward_kwargs.ref_result_file=$ref_result_file \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=$batch_size \
    data.val_batch_size=1024 \
    data.max_prompt_length=1024 \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL_PATH  \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$batch_size \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=65536 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=$n_rollout \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.logger=['console'] \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXP_NAME \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=2 \
    +trainer.save_training_data=true \
    +trainer.save_training_data_freq=1 \
    +trainer.train_data_save_dir="${CKPT_DIR}/training_data" \
    custom_reward_function.path="./src/tools/adapt_think_rm.py" \
    custom_reward_function.name="adapt_think_rm" \
    +mutual_information.enable=$ENABLE_MI \
    +mutual_information.enable_validation_mi=$ENABLE_VALIDATION_MI \
    +mutual_information.compute_freq=$MI_COMPUTE_FREQ \
    +mutual_information.num_examine=$MI_NUM_EXAMINE \
    +mutual_information.use_actor_model=$MI_USE_MODEL \
    +mutual_information.mi_batch_size=$MI_BATCH_SIZE \
    +mi_hierarchical_reward.tau_positive=$TAU_POSITIVE \
    +mi_hierarchical_reward.tau_negative=$TAU_NEGATIVE \
    +mi_hierarchical_reward.temperature=$TEMPERATURE \
    +mi_hierarchical_reward.verbose=$VERBOSE_MI_REWARD

echo "训练完成！检查点保存在: ${CKPT_DIR}"





