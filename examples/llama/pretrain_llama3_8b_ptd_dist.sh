#!/bin/bash

export CUDA_DEVICE_MAX_CONNECTIONS=1

GPUS_PER_NODE=8
MASTER_ADDR=10.0.0.13 
MASTER_PORT=6000
NNODES=2
NODE_RANK=$1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

# CKPT_SAVE_DIR="/home/MindSpeed-LLM/ckpt/llama3"
DATA_PATH="/workspace/Megatron-LM-deepseekv2/datasets/llama3/llama3_text_document"
TOKENIZER_MODEL="/home/MindSpeed-LLM/Llama-3-8b-hf/tokenizer.model"
CKPT_LOAD_DIR="your model ckpt path"
TP=8
PP=1

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

GPT_ARGS="
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --micro-batch-size 1 \
    --global-batch-size 2 \

    --use-flash-attn \
    --use-rotary-position-embeddings \
    --tokenizer-type NullTokenizer \
    --tokenizer-model ${TOKENIZER_MODEL} \
    --num-layers 32 \
    --hidden-size 4096 \
    --ffn-hidden-size 14336 \
    --num-attention-heads 32 \
    --group-query-attention \
    --num-query-groups 8 \
    --seq-length 4096 \
    --max-position-embeddings 4096 \
    --make-vocab-size-divisible-by 16032 \
    --untie-embeddings-and-output-weights \
    --disable-bias-linear \
    --attention-dropout 0.0 \
    --init-method-std 0.01 \
    --hidden-dropout 0.0 \
    --position-embedding-type rope \
    --normalization RMSNorm \
    --norm-epsilon 1e-5 \
    --swiglu \
    --no-masked-softmax-fusion \
    --attention-softmax-in-fp32 \
    --lr 1e-4 \
    --train-iters 3000 \
    --lr-decay-style cosine \
    --min-lr 1.25e-7 \
    --weight-decay 1e-1 \
    --lr-warmup-fraction 0.01 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --initial-loss-scale 4096 \
    --no-gradient-accumulation-fusion \
    --no-load-optim \
    --no-load-rng \
    --transformer-impl local \
    --bf16 \
    --vocab-size 128256   \
    --no-persist-layer-norm \
"
    # --accumulate-allreduce-grads-in-fp8
    # --accumulate_allreduce_grads_in_bf16
    # --overlap-grad-reduce
    # --ddp-bucket-size 100000000
DATA_ARGS="
    --data-path $DATA_PATH \
    --split 100,0,0
"

OUTPUT_ARGS="
    --log-interval 10 \
    --save-interval 5000 \
    --eval-interval 10000 \
    --eval-iters 0 \
"

# OUTPUT_ARGS="\
#     --log-interval 10 \
#     --save-interval 10000 \
#     --eval-interval 10 \
#     --tensorboard-dir /workspace/Megatron-LM-core7/logs/tensorboard_1 \
#     --log-batch-size-to-tensorboard \
#     --log-memory-to-tensorboard \
#     --log-timers-to-tensorboard \
#     --log-validation-ppl-to-tensorboard \
#     --log-world-size-to-tensorboard \
#     --tensorboard-queue-size 1000 \
#     --tensorboard-log-interval 10 \
#     --wandb-exp-name origin \
#     --wandb-project huawei-optimizer-low-bit \
#     --wandb-save-dir /workspace/Megatron-LM-core7/logs/wandb_1
# "

/opt/conda/envs/ModelLink/bin/torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $OUTPUT_ARGS \
    --optimizer adam8bit \
    --activation-quantization-type nf4 \
    --distributed-backend nccl \

    | tee ./logs/train_llama3_8b.log

