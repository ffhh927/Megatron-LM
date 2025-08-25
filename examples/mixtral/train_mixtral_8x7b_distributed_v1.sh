#!/bin/bash

# Runs Mixtral 8x7B model

export CUDA_DEVICE_MAX_CONNECTIONS=1

GPUS_PER_NODE=1
# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=${MASTER_PORT:-"6000"}
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

DATA_PATH="/workspace/megatron20241129/Megatron-LM/datasets/merged"
TOKENIZER_MODEL="/share/models/llama-2-7b/tokenizer.model"
DATA_PATH="/home/MindSpeed-LLM/dataset/llama3_text_document"
TOKENIZER_MODEL="/share/models/llama-2-7b/tokenizer.model"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE
    --nnodes $NNODES
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR
    --master_port $MASTER_PORT
)

MODEL_ARGS=(
    --micro-batch-size 1 \
    --global-batch-size 1 \
    --train-iters 476838 \
    --num-layers 2 \
    --hidden-size 5120 \
    --ffn-hidden-size 12288 \
    --num-attention-heads 128 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --multi-latent-attention \
    --kv-lora-rank 512 \
    --q-lora-rank 1536 \
    --qk-head-dim 128 \
    --qk-pos-emb-head-dim 64 \
    --v-head-dim 128 \
    --rotary-base 10000 \
    --no-rope-fusion \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --init-method-std 0.006 \
    --clip-grad 1.0 \
    --bf16 \
    --lr 2.4e-4 \
    --lr-decay-style constant \
    --min-lr 1.0e-5 \
    --lr-warmup-iters 2000 \
    --use-flash-attn \
    --position-embedding-type rope \
    --use-rotary-position-embeddings \
    --swiglu \
    --qk-layernorm \
    --disable-bias-linear \
    --no-bias-swiglu-fusion \
    --transformer-impl transformer_engine \
    --normalization LayerNorm \
    --untie-embeddings-and-output-weights \
    --norm-epsilon 1e-6 \
    --attention-softmax-in-fp32 \
    --adam-eps 1e-8 \
    --dataloader-type single \
    --no-bias-dropout-fusion \
    --no-persist-layer-norm \
    --sequence-parallel \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 1 \
)

MOE_ARGS=(
    --moe-ffn-hidden-size 1536 \
    --moe-router-topk 6 \
    --num-experts 160 \
    --moe-aux-loss-coeff 1e-2 \
    --moe-shared-expert-intermediate-size  3072 \
    --moe-layer-freq [0,1] \
    --expert-model-parallel-size 1 \
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm \
    --moe-router-load-balancing-type aux_loss \
)

DATA_ARGS=(
    --tokenizer-type Llama2Tokenizer 
    --tokenizer-model  $TOKENIZER_MODEL 
    --data-path $DATA_PATH 
    --split 99990,8,2
)



LOGGING_ARGS=(
    --log-interval 100 \
    --save-interval 10000 \
    --eval-interval 1000 \
    --eval-iters 0 \
    --no-load-optim \
    --no-load-rng
)

if [ -n "${WANDB_API_KEY}" ]; then
    LOGGING_ARGS+=(
        --wandb-project ${WANDB_PROJECT:-"Mixtral"}
        --wandb-exp-name ${WANDB_NAME:-"Mixtral_8x7B"}
    )
fi


torchrun ${DISTRIBUTED_ARGS[@]} pretrain_gpt.py \
    ${MODEL_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${LOGGING_ARGS[@]} 