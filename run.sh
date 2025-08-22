#!/bin/bash

# show ${RUNTIME_SCRIPT_DIR}
echo ${RUNTIME_SCRIPT_DIR}
# enter train workspace
cd ${RUNTIME_SCRIPT_DIR}

# 设置默认的warm up参数
export WARMUP_STEPS=${WARMUP_STEPS:-2000}
export WARMUP_METHOD=${WARMUP_METHOD:-cosine}
export BASE_LR=${BASE_LR:-0.001}
export BATCH_SIZE=${BATCH_SIZE:-256}
export MAXLEN=${MAXLEN:-101}
export HIDDEN_UNITS=${HIDDEN_UNITS:-32}
export NUM_BLOCKS=${NUM_BLOCKS:-1}
export NUM_EPOCHS=${NUM_EPOCHS:-3}
export NUM_HEADS=${NUM_HEADS:-1}
export DROPOUT_RATE=${DROPOUT_RATE:-0.2}
export L2_EMB=${L2_EMB:-0.0}
export DEVICE=${DEVICE:-cuda}
export MM_EMB_ID=${MM_EMB_ID:-81}
export TEMPERATURE=${TEMPERATURE:-0.1}

echo "=== 梯度Warm Up训练配置 ==="
echo "Warm Up步数: $WARMUP_STEPS"
echo "Warm Up方法: $WARMUP_METHOD"
echo "基础学习率: $BASE_LR"
echo "批次大小: $BATCH_SIZE"
echo "最大序列长度: $MAXLEN"
echo "隐藏单元数: $HIDDEN_UNITS"
echo "Transformer块数: $NUM_BLOCKS"
echo "训练轮数: $NUM_EPOCHS"
echo "注意力头数: $NUM_HEADS"
echo "Dropout率: $DROPOUT_RATE"
echo "L2正则化: $L2_EMB"
echo "设备: $DEVICE"
echo "多模态特征ID: $MM_EMB_ID"
echo "InfoNCE温度参数: $TEMPERATURE"
echo "=========================="

# 使用梯度warm up训练模型
python -u main.py \
    --batch_size $BATCH_SIZE \
    --lr $BASE_LR \
    --maxlen $MAXLEN \
    --warmup_steps $WARMUP_STEPS \
    --warmup_method $WARMUP_METHOD \
    --hidden_units $HIDDEN_UNITS \
    --num_blocks $NUM_BLOCKS \
    --num_epochs $NUM_EPOCHS \
    --num_heads $NUM_HEADS \
    --dropout_rate $DROPOUT_RATE \
    --l2_emb $L2_EMB \
    --device $DEVICE \
    --mm_emb_id $MM_EMB_ID \
    --temperature $TEMPERATURE
