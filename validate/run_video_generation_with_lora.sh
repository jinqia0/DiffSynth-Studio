#!/bin/bash

# 手动修改以下参数
LORA_PATH="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B_lora_5e4/step-3000.safetensors"  # Lora模型路径
OUTPUT_DIR="validate/results/lora-5e4"  # 输出目录

GPU_IDS="0,1,2,3,4,5,6,7"  # 设置可见的GPU，用逗号分隔
PROMPT_FILE="validate/prompt.txt"  # 提示词文件路径，每行一个提示词
NUM_VIDEOS_PER_PROMPT=5  # 每个提示词生成的视频数量

# 从GPU_IDS自动获取GPU数量
NUM_GPUS=$(echo "${GPU_IDS}" | tr ',' '\n' | wc -l)

# 创建时间戳目录
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULT_DIR="${OUTPUT_DIR}/${TIMESTAMP}"
LOG_DIR="${RESULT_DIR}/logs"
PROMPT_SPLIT_DIR="${RESULT_DIR}/prompt_splits"
mkdir -p "${RESULT_DIR}"
mkdir -p "${LOG_DIR}"
mkdir -p "${PROMPT_SPLIT_DIR}"

# 捕获Ctrl+C信号，结束所有后台进程
cleanup() {
    echo "接收到中断信号，正在结束所有进程..."
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "结束进程 $pid"
            kill "$pid"
        fi
    done
    wait
    echo "所有进程已结束"
    exit 1
}

# 捕获信号
trap cleanup SIGINT SIGTERM

# 使用txt_split.py分割提示词文件
echo "正在分割提示词文件..."
python validate/txt_split.py -i "${PROMPT_FILE}" -n "${NUM_GPUS}" -o "${PROMPT_SPLIT_DIR}"
echo "提示词文件已分割完成，分割文件保存在: ${PROMPT_SPLIT_DIR}"

# 用于存储后台进程ID的数组
declare -a pids

# GPU运行使用Lora的任务
echo "启动 $NUM_GPUS 个GPU的任务 (使用Lora)..."
gpu_ids=(${GPU_IDS//,/ })
for ((i=0; i<NUM_GPUS; i++)); do
    current_gpu_id=${gpu_ids[$i]}
    echo "启动GPU ${current_gpu_id} 任务 (使用Lora)..."
    # 使用分割后的提示词文件
    split_prompt_file="${PROMPT_SPLIT_DIR}/part_${i}.txt"
    python validate/video_generator.py \
        --prompt_file "${split_prompt_file}" \
        --lora_path "${LORA_PATH}" \
        --device "cuda:${current_gpu_id}" \
        --random_seed \
        --output_dir $RESULT_DIR \
        --num_videos_per_prompt "${NUM_VIDEOS_PER_PROMPT}" &>> "${LOG_DIR}/gpu_${current_gpu_id}_with_lora.log" &
    
    pids+=($!)
    echo "启动的进程ID: ${pids[-1]}"
done

echo "所有任务已提交，等待完成..."
wait

echo "所有视频生成任务已完成，结果保存在: ${RESULT_DIR}"
