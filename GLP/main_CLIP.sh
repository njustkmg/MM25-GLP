#!/bin/bash

# 定义 noise_ratio 和 experiments 的映射关系
declare -A experiment_map=(
#    [0]="ex4_clip_f30k_0"
#    [0.2]="ex4_clip_coco_20"
#    [0.4]="ex4_clip_coco_40"
#    [0.6]="ex4_clip_coco_60"
    [0]="clip_cc_0"
    # 可以继续添加更多的映射关系
)

# 遍历 experiment_map 中的每个键值对
for noise_ratio in "${!experiment_map[@]}"; do
    experiment=${experiment_map[$noise_ratio]}
    echo "Running with noise_ratio: $noise_ratio"
    python main_CLIP.py \
    --experiments $experiment \
    --noise_ratio $noise_ratio \
    --noise_file annotations/scan_split/${noise_ratio}_noise_aware_train_caps.txt \
    --dataset_root /root_path/CC95K \
    --dataset cc \
    --num_anns 1 \
    --batch_size 256 \
    --epochs 5 \
    --lr 5e-7 \
    --seed 42
done
