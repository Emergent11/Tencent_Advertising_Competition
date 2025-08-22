import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import MyDataset
from model import BaselineModel

# 获取命令行参数
def get_args():
    parser = argparse.ArgumentParser()

    # 训练参数
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # 梯度warm up参数
    parser.add_argument('--warmup_steps', default=2000, type=int, help='梯度warm up的步数')
    parser.add_argument('--warmup_method', default='linear', type=str, choices=['linear', 'cosine', 'exponential'], help='warm up方法：linear、cosine或exponential')

    # Baseline模型结构参数
    parser.add_argument('--hidden_units', default=32, type=int)
    parser.add_argument('--num_blocks', default=1, type=int)
    parser.add_argument('--num_epochs', default=3, type=int)
    parser.add_argument('--num_heads', default=1, type=int)
    parser.add_argument('--dropout_rate', default=0.2, type=float)
    parser.add_argument('--l2_emb', default=0.0, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--inference_only', action='store_true')
    parser.add_argument('--state_dict_path', default=None, type=str)
    parser.add_argument('--norm_first', action='store_true')

    # 多模态特征ID
    parser.add_argument('--mm_emb_id', nargs='+', default=['81'], type=str, choices=[str(s) for s in range(81, 87)])
    
    # InfoNCE损失参数
    parser.add_argument('--temperature', default=0.1, type=float, help='InfoNCE损失的温度参数，控制对比学习难度')

    args = parser.parse_args()

    return args

if __name__ == '__main__':
    # 创建日志和TensorBoard事件目录
    Path(os.environ.get('TRAIN_LOG_PATH')).mkdir(parents=True, exist_ok=True)
    Path(os.environ.get('TRAIN_TF_EVENTS_PATH')).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(os.environ.get('TRAIN_LOG_PATH'), 'train.log'), 'w')
    writer = SummaryWriter(os.environ.get('TRAIN_TF_EVENTS_PATH'))
    # 获取数据路径
    data_path = os.environ.get('TRAIN_DATA_PATH')

    # 解析参数
    args = get_args()
    # 加载数据集
    dataset = MyDataset(data_path, args)
    # 划分训练集和验证集
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=dataset.collate_fn
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn
    )
    usernum, itemnum = dataset.usernum, dataset.itemnum
    feat_statistics, feat_types = dataset.feat_statistics, dataset.feature_types

    # 构建模型
    model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)

    # 参数初始化
    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except Exception:
            pass

    # 将padding的embedding初始化为0
    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    model.user_emb.weight.data[0, :] = 0

    for k in model.sparse_emb:
        model.sparse_emb[k].weight.data[0, :] = 0

    epoch_start_idx = 1

    # 如果有预训练权重则加载
    if args.state_dict_path is not None:
        try:
            model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6 :]
            epoch_start_idx = int(tail[: tail.find('.')]) + 1
        except:
            print('failed loading state_dicts, pls check file path: ', end="")
            print(args.state_dict_path)
            raise RuntimeError('failed loading state_dicts, pls check file path!')

    # 损失函数和优化器
    # 使用InfoNCE损失替代BCE损失
    def infonce_loss(user_repr, pos_repr, neg_repr, loss_mask, temperature=0.1):
        """
        计算InfoNCE损失
        
        Args:
            user_repr: 用户表示 [batch_size, maxlen, hidden_units]
            pos_repr: 正样本表示 [batch_size, maxlen, hidden_units]
            neg_repr: 负样本表示 [batch_size, maxlen, hidden_units]
            loss_mask: 损失掩码 [batch_size, maxlen]
            temperature: 温度参数，控制对比学习的难度
            
        Returns:
            loss: InfoNCE损失值
        """
        # 只对有效的序列位置计算损失
        valid_indices = torch.where(loss_mask)
        if len(valid_indices[0]) == 0:
            return torch.tensor(0.0, device=user_repr.device, requires_grad=True)
            
        batch_indices, seq_indices = valid_indices
        
        # 获取有效的用户表示和正负样本表示
        user_valid = user_repr[batch_indices, seq_indices]  # [num_valid, hidden_units]
        pos_valid = pos_repr[batch_indices, seq_indices]    # [num_valid, hidden_units]
        neg_valid = neg_repr[batch_indices, seq_indices]    # [num_valid, hidden_units]
        
        # 计算相似度
        pos_sim = torch.sum(user_valid * pos_valid, dim=1) / temperature  # [num_valid]
        neg_sim = torch.sum(user_valid * neg_valid, dim=1) / temperature  # [num_valid]
        
        # 计算InfoNCE损失
        logits = torch.stack([pos_sim, neg_sim], dim=1)  # [num_valid, 2]
        labels = torch.zeros(len(batch_indices), dtype=torch.long, device=user_repr.device)  # 正样本为0
        
        # 使用交叉熵损失
        loss = torch.nn.functional.cross_entropy(logits, labels)
        
        return loss
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    # 学习率调度器 - 实现梯度warm up
    class WarmupScheduler:
        """学习率warm up调度器"""
        
        def __init__(self, optimizer, warmup_steps, warmup_method='linear', base_lr=None):
            self.optimizer = optimizer
            self.warmup_steps = warmup_steps
            self.warmup_method = warmup_method
            self.base_lr = base_lr or optimizer.param_groups[0]['lr']
            self.step_count = 0
            
        def get_lr_multiplier(self, step):
            """计算学习率倍数"""
            if step >= self.warmup_steps:
                return 1.0
            
            if self.warmup_method == 'linear':
                # 线性warm up: lr = base_lr * (step / warmup_steps)
                return step / self.warmup_steps
            elif self.warmup_method == 'cosine':
                # 余弦warm up: lr = base_lr * 0.5 * (1 + cos(π * (1 - step/warmup_steps)))
                return 0.5 * (1 + np.cos(np.pi * (1 - step / self.warmup_steps)))
            elif self.warmup_method == 'exponential':
                # 指数warm up: lr = base_lr * (step / warmup_steps)^2
                return (step / self.warmup_steps) ** 2
            else:
                return step / self.warmup_steps
        
        def step(self):
            """更新学习率"""
            lr_multiplier = self.get_lr_multiplier(self.step_count)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.base_lr * lr_multiplier
            self.step_count += 1
            return lr_multiplier
        
        def get_current_lr(self):
            """获取当前学习率"""
            return self.optimizer.param_groups[0]['lr']
    
    # 创建warm up调度器
    scheduler = WarmupScheduler(
        optimizer=optimizer,
        warmup_steps=args.warmup_steps,
        warmup_method=args.warmup_method,
        base_lr=args.lr
    )

    # 记录指标
    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    global_step = 0
    print("Start training")
    print(f"Warm up配置: 步数={args.warmup_steps}, 方法={args.warmup_method}, 基础学习率={args.lr}")
    # 训练主循环
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.train()
        if args.inference_only:
            break
        # 训练集循环
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)
            
            # 更新学习率（实现梯度warm up）
            lr_multiplier = scheduler.step()
            current_lr = scheduler.get_current_lr()
            
            # 前向传播
            user_repr, pos_repr, neg_repr, loss_mask = model(
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat
            )
            optimizer.zero_grad()
            
            # 使用InfoNCE损失
            loss = infonce_loss(user_repr, pos_repr, neg_repr, loss_mask, temperature=args.temperature)

            # 日志记录
            log_json = json.dumps(
                {
                    'global_step': global_step, 
                    'loss': loss.item(), 
                    'epoch': epoch, 
                    'time': time.time(),
                    'lr': current_lr,
                    'lr_multiplier': lr_multiplier
                }
            )
            log_file.write(log_json + '\n')
            log_file.flush()
            print(log_json)

            writer.add_scalar('Loss/train', loss.item(), global_step)
            writer.add_scalar('Learning_Rate/train', current_lr, global_step)
            writer.add_scalar('LR_Multiplier/train', lr_multiplier, global_step)

            global_step += 1

            # L2正则化
            for param in model.item_emb.parameters():
                loss += args.l2_emb * torch.norm(param)
            loss.backward()
            optimizer.step()

        # 验证集评估
        model.eval()
        valid_loss_sum = 0
        for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)
            user_repr, pos_repr, neg_repr, loss_mask = model(
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat
            )
            loss = infonce_loss(user_repr, pos_repr, neg_repr, loss_mask, temperature=args.temperature)
            valid_loss_sum += loss.item()
        valid_loss_sum /= len(valid_loader)
        writer.add_scalar('Loss/valid', valid_loss_sum, global_step)

        # 保存模型
        save_dir = Path(os.environ.get('TRAIN_CKPT_PATH'), f"global_step{global_step}.valid_loss={valid_loss_sum:.4f}")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")

    print("Done")
    writer.close()
    log_file.close()
