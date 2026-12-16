# Vesicle DNA Nanotube Counting & 3D Length Measurement Model

基于单张 2D 荧光显微照片，重建油酸囊泡（Oleic Acid Vesicle）内部三维无模糊 Z-stack，并自动完成 **DNA 纳米管计数** 与 **三维真实弧长测量**。

详细技术架构与模拟训练方案见：**[docs/technical_proposal.md](docs/technical_proposal.md)**。

## 目录结构

```text
vesicle_DNAnanotube_counting_model/
├── configs/                # 物理光学模拟参数与训练超参数 (YAML)
├── data/                   # 模拟数据集、真实显微图像与推理输出 (Git 忽略数据文件)
├── docs/                   # 项目技术方案与架构设计文档
├── notebooks/              # PSF 标定、仿真对比与 Napari 3D 可视化调试
├── scripts/                # 数据生成、训练、评估、单图推理命令行入口
├── src/vesicle_dna/        # 核心代码包
│   ├── simulation/         # 球形限域 WLC 纳米管几何建模 + 3D PSF 光学卷积 + 噪声模拟
│   ├── datasets/           # 在线/离线 2D->3D 配对数据集
│   ├── models/             # 2D-to-3D Asymmetric U-Net 与多任务损失函数
│   ├── postprocess/        # 3D 骨架提取、切向场交叉解耦、B-样条拟合计数与测长
│   └── utils/              # OME-TIFF 读写与三维可视化工具
└── tests/                  # 几何与三维测长精度单元测试
```

## 快速开始

```bash
# 以可编辑模式安装项目依赖
pip install -e ".[dev]"

# 1. 生成模拟训练数据
python scripts/generate_dataset.py --config configs/simulation.yaml --num-samples 500

# 2. 训练 2D -> 3D 重建网络
python scripts/train.py --sim-config configs/simulation.yaml --train-config configs/train.yaml

# 3. 输入单张真实照片输出模拟 Z-stack (.tif) 及计数/长度报表
python scripts/predict.py --input data/real_raw/sample.tif --checkpoint checkpoints/best.pt
```
