#!/bin/bash

# 定义 noise_ratio 和 experiments 的映射关系

declare -A experiment_map=(
    [0.4]="GPP_train_f30k_40"
)

# 遍历 experiment_map 中的每个键值对
for noise_ratio in "${!experiment_map[@]}"; do
    experiment=${experiment_map[$noise_ratio]}
    echo "Running with noise_ratio: $noise_ratio"
    python main_GPP_queue_ema.py \
    --experiments $experiment \
    --noise_ratio $noise_ratio \
    --noise_file annotations/scan_split/${noise_ratio}_noise_aware_train_caps.txt \
    --dataset_root /root_path/f30k \
    --dataset f30k \
    --batch_size 256 \
    --epochs 5 \
    --lr 5e-7 \
    --seed 42 \
    --test_frequency 200 \
    --queue_len 100 \
    --device 4 \
    --lp_alpha 0.9 \
    --ik 3 \
    --ck 3
done
