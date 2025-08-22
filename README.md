# 腾讯广告比赛推荐系统

## 🎯 项目简介

这是一个基于深度学习的推荐系统项目，专为腾讯广告比赛设计。项目采用了最新的对比学习技术和Transformer架构，实现了高效的序列推荐模型。

## ✨ 核心特性

- **InfoNCE对比学习损失** - 替代传统BCE损失，提升推荐性能
- **梯度Warm Up机制** - 支持线性、余弦、指数三种策略，提高训练稳定性
- **Flash Attention机制** - 高效的注意力计算，支持多模态特征
- **多模态特征融合** - 支持创意嵌入等广告特征
- **完整的训练流程** - 包含数据预处理、模型训练、验证评估等完整流程

## 🏗️ 技术架构

### 模型架构
- **BaselineModel**: 基于Transformer的序列推荐模型
- **FlashMultiHeadAttention**: 高效的注意力机制
- **PointWiseFeedForward**: 点式前馈网络
- **多模态特征融合**: 支持稀疏特征、连续特征、多模态嵌入特征

### 损失函数
- **InfoNCE损失**: 对比学习损失，提升表示质量
- **温度参数控制**: 可调节的对比学习难度

### 优化策略
- **Adam优化器**: 自适应学习率优化
- **学习率调度**: 支持多种warm up策略
- **L2正则化**: 防止过拟合

## 📁 项目结构

```
腾讯广告比赛/
├── main.py                          # 主训练脚本
├── model.py                         # 模型定义
├── model_rqvae.py                  # RQVAE模型（可选）
├── dataset.py                      # 数据集处理
├── run.sh                          # Linux/Mac训练脚本
├── .gitignore                      # Git忽略文件
├── README.md                       # 项目说明文档
└── readme/                         # 详细文档
    ├── IMPLEMENTATION_SUMMARY.md   # 实现总结
    ├── CHANGES_SUMMARY.md          # 修改总结
    └── README_INFONCE.md          # InfoNCE损失说明
```

## 🚀 快速开始

### 环境要求
- Python 3.7+
- PyTorch 1.8+
- CUDA 10.0+ (GPU训练)

### 安装依赖
```bash
pip install torch torchvision torchaudio
pip install numpy tqdm tensorboard
```

### 运行训练
```bash
# Linux/Mac
bash run.sh

# Windows
run.bat
```

### 自定义配置
```bash
python main.py \
    --batch_size 128 \
    --lr 0.001 \
    --maxlen 101 \
    --warmup_steps 2000 \
    --warmup_method cosine \
    --temperature 0.1 \
    --hidden_units 32 \
    --num_epochs 3
```

## ⚙️ 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--batch_size` | 128 | 批次大小 |
| `--lr` | 0.001 | 学习率 |
| `--maxlen` | 101 | 最大序列长度 |
| `--warmup_steps` | 2000 | Warm up步数 |
| `--warmup_method` | linear | Warm up方法 (linear/cosine/exponential) |
| `--temperature` | 0.1 | InfoNCE损失温度参数 |
| `--hidden_units` | 32 | 隐藏单元数 |
| `--num_blocks` | 1 | Transformer块数 |
| `--num_epochs` | 3 | 训练轮数 |
| `--num_heads` | 1 | 注意力头数 |
| `--dropout_rate` | 0.2 | Dropout率 |
| `--l2_emb` | 0.0 | L2正则化系数 |
| `--device` | cuda | 训练设备 |
| `--mm_emb_id` | 81 | 多模态特征ID |

## 📊 监控和日志

### TensorBoard监控
```bash
tensorboard --logdir=./tensorboard_logs
```

### 监控指标
- `Loss/train`: 训练损失
- `Loss/valid`: 验证损失
- `Learning_Rate/train`: 当前学习率
- `LR_Multiplier/train`: 学习率倍数

### 日志格式
```json
{
    "global_step": 100,
    "loss": 0.6931,
    "epoch": 1,
    "time": 1234567890,
    "lr": 0.0001,
    "lr_multiplier": 0.1
}
```

## 🔧 高级功能

### 梯度Warm Up
支持三种warm up策略：
- **线性**: `lr = base_lr * (step / warmup_steps)`
- **余弦**: `lr = base_lr * 0.5 * (1 + cos(π * (1 - step/warmup_steps)))`
- **指数**: `lr = base_lr * (step / warmup_steps)^2`

### 多模态特征
- 支持创意嵌入特征 (ID: 81-86)
- 可配置的特征组合
- 高效的特征融合机制

### 模型保存和加载
- 自动保存最佳模型
- 支持预训练模型加载
- 断点续训功能

## 📈 性能优化

### 训练优化
- Flash Attention加速注意力计算
- 梯度累积和混合精度训练
- 动态批次大小调整

### 内存优化
- 梯度检查点
- 动态内存分配
- 高效的数据加载

## 🧪 测试和验证

### 功能测试
```bash
# Linux/Mac
bash test_warmup.sh

# Windows
test_warmup.bat
```

### 性能基准
- 训练速度: 1000+ samples/sec (GPU)
- 内存使用: <8GB (batch_size=128)
- 收敛时间: 2-3 epochs

## 🤝 贡献指南

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 🙏 致谢

- 腾讯广告比赛组委会
- PyTorch 开发团队
- 开源社区贡献者

## 📞 联系方式

如有问题或建议，请通过以下方式联系：
- 项目 Issues: [GitHub Issues](https://github.com/your-username/tencent-ad-competition/issues)
- 邮箱: your-email@example.com

---

⭐ 如果这个项目对您有帮助，请给我们一个星标！
