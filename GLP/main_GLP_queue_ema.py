"""
添加队列特征参与LP构建,并且使用ema输出特征的构建
"""

import os
import matplotlib.pyplot as plt
from params import parse_args

# 解析命令行参数
args = parse_args()

# 确保 args 中包含 device 参数
if not hasattr(args, 'device'):
    raise ValueError("args must contain a 'device' parameter")

# 设置 CUDA_VISIBLE_DEVICES 环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = args.device
# os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import torch
import torch.nn as nn
import clip
from clip.criterions import ReWeightLoss
from torch import optim
from util import set_seed_logger, get_logger

from scheduler import cosine_lr
from eval import evaluate, evaluate_1K
from data import prepare_dataloader
from LP_construct import do_transductive_lp
from visualize import plot_score_matrix_heatmap
import numpy as np
from tqdm import tqdm
from clip.EMA import SampleQueue, EMA

global logger


def main():
    global logger
    seed = set_seed_logger(args)
    dir_path = os.path.join(args.checkpoint_path, args.experiments)
    if not os.path.exists(dir_path):
        os.mkdir(dir_path)
    logger = get_logger(os.path.join(dir_path, "log.txt"))

    logger.info("Effective parameters:")
    for key in sorted(args.__dict__):
        logger.info("  <<< {}: {}".format(key, args.__dict__[key]))

    device = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model_clip, preprocess = clip.clip.load(args.vision_model, device=device,
                                            jit=False)  # Must set jit=False for training

    if args.resume:
        checkpoint = torch.load(args.resume)
        model = model_clip
        model.load_state_dict(checkpoint['state_dict'])
        logger.info("Loaded model from {}".format(args.resume))
    else:
        model = model_clip
        logger.info("Model Initialized!")

    model = model.cuda()
    ema = EMA(model, decay=args.ema_decay)  # 设定EMA衰减率

    # 读取训练集数据
    dataloader = prepare_dataloader(args, args.dataset_root, preprocess, logger,
                                    'train_base')
    train_dataloader, train_length = dataloader['train_base']  # train_length是总样本量
    dataloader_dev = prepare_dataloader(args, args.dataset_root, preprocess, logger, 'dev')  # 读取验证集
    dev_dataloader, dev_length = dataloader_dev['dev']

    loss = ReWeightLoss()
    # loss = TotalLoss()
    loss = loss.cuda()

    dataloader_len = len(train_dataloader)
    total_steps = dataloader_len * args.epochs  # 总batch训练步数 = dataloader中的batch总数量 * 训练轮数

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                            weight_decay=args.weight_decay)
    # Params used from paper, the lr is smaller, more safe for fine tuning to new dataset
    scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)

    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", train_length)
    logger.info("  Batch size = %d", args.batch_size)
    logger.info("  Num steps = %d", total_steps)

    best_score = 0
    no_improvement_count = 0
    stop_flag = False

    # 创建空队列
    image_queue = SampleQueue(max_size=args.queue_len, strategy='FIFO')
    text_queue = SampleQueue(max_size=args.queue_len, strategy='FIFO')

    # ======================LP_weight of clean/noise set visualize========================
    global clean_weight_list, noisy_weight_list
    clean_weight_list = []
    noisy_weight_list = []

    for epoch in range(args.epochs):
        # 实现一轮训练
        model.train()
        _ce_loss = 0

        for idx, batch in enumerate(train_dataloader):  # idx从0开始,每训练一个batch即一个step

            step = dataloader_len * epoch + idx  # 全局的step
            scheduler(step)

            images, texts, is_clean, _ = batch
            images = images.cuda()
            texts = texts.cuda()

            # 使用EMA参数进行前向推理
            ema.apply_shadow()
            with torch.no_grad():
                image_features, text_features, _, _ = model(images, texts)

            # --------------方法模块1:标签传播分类结果作为先验--------添加标签传播模块得到的结果-----------------------
            # ------------添加队列特征也参与标签传播--------------
            if image_queue.get_samples() is None:
                image_features_lp = image_features
                text_features_lp = text_features
            else:
                image_features_queue = image_queue.get_samples()
                text_features_queue = text_queue.get_samples()
                image_features_lp = torch.cat((image_features, image_features_queue))
                text_features_lp = torch.cat((text_features, text_features_queue))
            # 执行image-to-text标签传播
            i2t_lp_matrix = do_transductive_lp(image_features_lp, text_features_lp, unclass_k=args.ik, class_k=args.ck,
                                               gamma=10,
                                               alpha=args.lp_alpha,
                                               scale_sim=False)  # [img_nodes, text_nodes]
            # i2t_lp_matrix = torch.from_numpy(i2t_lp_matrix)
            # normalization
            row_max = i2t_lp_matrix.max(dim=1, keepdim=True).values  # 按行沿列方向取最大值,即对每一行中的元素求最大值
            # 避免除以0的情况,将0值替换成1
            row_max[row_max == 0] = 1
            i2t_lp_matrix_normal = i2t_lp_matrix / row_max
            i2t_lp_matrix_normal = i2t_lp_matrix_normal[:image_features.shape[0], :image_features.shape[0]]

            # 执行text-to-image标签传播
            t2i_lp_matrix = do_transductive_lp(text_features_lp, image_features_lp, unclass_k=args.ik, class_k=args.ck,
                                               gamma=10,
                                               alpha=args.lp_alpha, scale_sim=False)
            # t2i_lp_matrix = torch.from_numpy(t2i_lp_matrix)  # [text_nodes, img_nodes]
            col_max = t2i_lp_matrix.max(dim=1, keepdim=True).values
            col_max[col_max == 0] = 1
            t2i_lp_matrix_normal = t2i_lp_matrix / col_max
            t2i_lp_matrix_normal = t2i_lp_matrix_normal[:text_features.shape[0], :text_features.shape[0]]
            lp_matrix_normal = (i2t_lp_matrix_normal + t2i_lp_matrix_normal.T) / 2

            confidence = torch.diag(lp_matrix_normal).cuda()

            # 将判断为干净样本对的样本对加入queue队列中
            c_images = image_features[confidence > 0.9]
            c_texts = text_features[confidence > 0.9]
            image_queue.update(c_images)
            text_queue.update(c_texts)

            # ====== 将 weight 根据 is_clean 区分收集到不同列表 ====== #
            # 假设 is_clean 为 0/1，或 bool，需要先转到 CPU 再做处理
            is_clean_cpu = is_clean.detach().cpu().numpy()
            weight_cpu = confidence.detach().cpu().numpy()
            for w, c in zip(weight_cpu, is_clean_cpu):
                if c:  # 如果是 clean
                    clean_weight_list.append(w)
                else:
                    noisy_weight_list.append(w)

            model.train()
            # 恢复原始训练参数
            ema.restore()
            _, _, logits_per_image, logits_per_text = model(images, texts)
            # 计算 ce loss
            i2t_wei_loss, t2i_wei_loss = loss(logits_per_image, logits_per_text, confidence)
            final_loss = (i2t_wei_loss + t2i_wei_loss) / 2

            optimizer.zero_grad()
            final_loss.backward()
            optimizer.step()
            ema.update()  # 更新ema
            _ce_loss += float(final_loss)

            if (idx % args.display == 0) and (idx != 0):
                logger.info("Epoch: %d/%d, step:%d/%d, lr: %.8f, ce_loss: %f", epoch + 1, args.epochs, idx,
                            dataloader_len, optimizer.param_groups[0]['lr'], _ce_loss / args.display)
                _ce_loss = 0

            if (step + 1) % args.test_frequency == 0:
                # 在验证集上进行测试,保存最佳模型权重
                logger.info("Eval on val dataset")
                ema.apply_shadow()  # 使用EMA权重
                model.eval()  # 切换到验证模式
                eval_Rank = evaluate(model, dev_dataloader, 'dev', logger)

                if best_score <= eval_Rank:
                    best_score = eval_Rank
                    # 保存最佳模型权重
                    save_path = os.path.join(dir_path, f'step{step + 1}.pt')
                    torch.save(
                        {
                            "step": step + 1,
                            "name": args.name,
                            "state_dict": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                        },
                        save_path,
                    )
                    logger.info("The best model. Saved checkpoint {} (step {})".format(save_path, step + 1))
                    # 重置早停计数器
                    no_improvement_count = 0
                else:
                    logger.info("Not the best model. Not save. ")
                    # 增加早停计数器
                    no_improvement_count += 1

                logger.info("The best model is: {}, the R1 is: {:.4f}".format(save_path, best_score))
                plot_weight_distribution(clean_weight_list, noisy_weight_list, step, save_dir=dir_path)
                clean_weight_list = []
                noisy_weight_list = []

                ema.restore()  # 还原模型权重
                model.train()  # 训练模式恢复

        #     if no_improvement_count >= 4:
        #         logger.info("Early stopping after {} consecutive validations without improvement.".format(
        #             no_improvement_count))
        #         stop_flag = True
        #         break  # 停止训练
        # if stop_flag:
        #     break
    return


def plot_weight_distribution(clean_weights, noisy_weights, step, save_dir="weight_figs"):
    """
    绘制 clean 与 noisy 样本的 weight 分布直方图，并保存到文件。
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    plt.figure(figsize=(6, 4))
    # 可以根据需要设定 bins 的数量
    bins = np.linspace(0, 1, 100)

    plt.hist(clean_weights, bins=bins, alpha=0.5, color='green', label='Clean Pairs')
    plt.hist(noisy_weights, bins=bins, alpha=0.5, color='red', label='Noisy Pairs')

    plt.xlabel("Weight Value")
    plt.ylabel("Sample Num")
    plt.title(f"Weight Distribution (step={step + 1})")
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"weight_dist_step_{step + 1}.pdf")
    # 保存高分辨率图像（支持矢量格式）
    plt.savefig(save_path,  # 保存为 PDF（矢量图，推荐）
                format='pdf',
                bbox_inches='tight',  # 去除多余白边
                dpi=300)
    plt.close()
    print(f"==> Saved weight distribution figure at {save_path}")


if __name__ == '__main__':
    main()
