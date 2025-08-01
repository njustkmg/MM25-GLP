"""
CLIP: https://github.com/openai/CLIP/issues/57
This part of the project references a basic fine-tuning framework offered by: https://github.com/leolee99/CLIP_ITM
微调CLIP实现的Image-Text Matching任务的一个简单版本
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
import torch.nn as nn
import clip
from torch import optim
from util import set_seed_logger, get_logger
from params import parse_args
from scheduler import cosine_lr
from eval import evaluate, evaluate_1K
from data import prepare_dataloader

global logger


# https://github.com/openai/CLIP/issues/57
def convert_models_to_fp32(model):
    for p in model.parameters():
        p.data = p.data.float()
        p.grad.data = p.grad.data.float()


def main():
    global logger
    args = parse_args()

    seed = set_seed_logger(args)
    dir_path = os.path.join(args.checkpoint_path, args.experiments)
    if not os.path.exists(dir_path):
        os.mkdir(dir_path)
    logger = get_logger(os.path.join(dir_path, "log.txt"))

    logger.info("Effective parameters:")
    for key in sorted(args.__dict__):
        logger.info("  <<< {}: {}".format(key, args.__dict__[key]))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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

    # 读取训练集数据
    dataloader = prepare_dataloader(args, args.dataset_root, preprocess, logger, 'train_base')  # , subset_size=250000
    train_dataloader, train_length = dataloader['train_base']
    dataloader_dev = prepare_dataloader(args, args.dataset_root, preprocess, logger, 'dev')  # 验证集读取
    dev_dataloader, dev_length = dataloader_dev['dev']

    loss_img = nn.CrossEntropyLoss()
    loss_txt = nn.CrossEntropyLoss()

    loss_img = loss_img.cuda()
    loss_txt = loss_txt.cuda()

    dataloader_len = len(train_dataloader)
    total_steps = train_length * args.epochs  # 总batch训练步数

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                            weight_decay=args.weight_decay)  # Params used from paper, the lr is smaller, more safe for fine tuning to new dataset
    scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)

    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", train_length)
    logger.info("  Batch size = %d", args.batch_size)
    logger.info("  Num steps = %d", total_steps)

    best_score = 0
    no_improvement_count = 0
    stop_flag = False
    for epoch in range(args.epochs):
        model.train()
        sloss = 0

        for idx, batch in enumerate(train_dataloader):
            step = dataloader_len * epoch + idx
            scheduler(step)

            optimizer.zero_grad()

            images, texts, _, _ = batch
            images = images.cuda()
            texts = texts.cuda()

            _, _, logits_per_image, logits_per_text = model(images, texts)
            ground_truth = torch.arange(len(images), dtype=torch.long).cuda()
            total_loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2

            total_loss.backward()
            sloss += float(total_loss)
            optimizer.step()

            if (idx % args.display == 0) and (idx != 0):
                logger.info("Epoch: %d/%d, step:%d/%d, lr: %.8f, loss: %f", epoch + 1, args.epochs, idx,
                            len(train_dataloader), optimizer.param_groups[0]['lr'], sloss / args.display)
                sloss = 0

            if (step + 1) % args.test_frequency == 0:
                # 在验证集上进行测试,保存最佳模型权重
                logger.info("Eval on val dataset")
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
                model.train()  # 训练模式恢复
            if no_improvement_count >= 4:
                logger.info("Early stopping after {} consecutive validations without improvement.".format(
                    no_improvement_count))
                stop_flag = True
                break  # 停止训练
        if stop_flag:
            break
    return


if __name__ == '__main__':
    main()
