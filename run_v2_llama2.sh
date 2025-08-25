
CODE_PATH="/workspace/Megatron-LM-deepseekv2"
PYTHON_PATH="/opt/conda/envs/ModelLink/bin/python"
MASTER_ADD=10.0.0.13
run_cmd="bash /workspace/Megatron-LM-deepseekv2/examples/llama/pretrain_llama2_7b_ptd_dist.sh"
eval_code="${run_cmd} 0 "
ssh -n -f 10.0.0.14 -p 6667 "sh -c 'cd $CODE_PATH; ${run_cmd} 1 '"&


eval ${eval_code}
