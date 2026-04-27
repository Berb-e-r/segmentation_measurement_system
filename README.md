# 图像分割与目标测量系统

一个面向计算机视觉的完整Python项目。项目覆盖了从数据集检查、分割模型训练、模型评估，到分割后处理测量、结果可视化和 Gradio Web Demo 的完整闭环。

## 1. 项目简介

本项目实现了一个完整的图像分割与目标测量系统，支持：

- 输入图像并进行目标分割
- 输出分割掩膜
- 对掩膜进行后处理与几何测量
- 提取面积、轮廓、周长、外接框、长轴、短轴、长宽比、质心、骨架长度等指标
- 输出测量表格和可视化叠加结果
- 通过 Gradio 提供可交互 Web Demo

项目默认以“细长细粒度目标分割”为目标场景设计，适合展示：

- 细粒度目标分割能力
- 图像预处理与数据组织能力
- 模型训练与评估能力
- 分割后处理和几何测量能力
- 工程化项目组织能力
- Demo 搭建与展示能力

## 2. 项目亮点

- 支持 `U-Net` 和 `DeepLabV3` 两种分割模型，便于展示基础模型能力和工程扩展能力
- 支持数据集完整性检查，包括图像/掩膜缺失、损坏、尺寸不一致和拆分报告输出
- 支持二分类和多分类单通道掩膜
- 支持自动保存训练日志、最优权重、训练曲线、评估结果和预测可视化
- 测量模块独立封装，可直接作用于任意分割掩膜
- 针对细长目标实现了骨架长度近似计算，适合裂纹、纤维、条状目标等场景
- 提供 `prepare_demo_dataset.py`，即使没有真实数据，也可以快速生成一套可跑通的合成数据集
- 提供 Gradio Demo，适合本地演示和面试展示

## 3. 技术栈

- Python 3.10+
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- scikit-image
- scikit-learn
- PyYAML
- Gradio

## 4. 项目结构

```text
segmentation_measurement_system/
├── app.py
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── data/
│   ├── images/
│   ├── masks/
│   ├── reports/
│   └── splits/
├── models/
├── outputs/
│   ├── eval/
│   ├── infer/
│   ├── measure/
│   ├── train/
│   └── vis/
└── src/
    ├── __init__.py
    ├── data_check.py
    ├── dataset.py
    ├── evaluate.py
    ├── infer.py
    ├── measure.py
    ├── model_factory.py
    ├── prepare_demo_dataset.py
    ├── train.py
    ├── utils.py
    └── visualize.py
```

## 5. 数据集格式说明

### 5.1 基础格式

项目采用常见的“图像 + mask”配对格式：

```text
data/
├── images/
│   ├── sample_0001.png
│   ├── sample_0002.png
│   └── ...
└── masks/
    ├── sample_0001.png
    ├── sample_0002.png
    └── ...
```

要求：

- 图像与掩膜文件名保持同名配对
- 掩膜默认使用单通道 PNG
- 二分类时：背景为 `0`，前景可为 `1` 或 `255`
- 多分类时：掩膜像素值范围为 `0 ~ num_classes-1`
- 其中 `0` 默认视为背景类

### 5.2 二分类说明

- `num_classes=1` 表示二分类前景分割
- 训练时内部会自动将掩膜二值化为 `{0, 1}`

### 5.3 多分类说明

- `num_classes > 1` 时，表示总类别数包含背景类
- 例如：
  - 背景：0
  - 类别1：1
  - 类别2：2
  - 类别3：3

## 6. 数据集检查与划分

运行：

```bash
python src/data_check.py
```

默认会完成：

- 图像和 mask 配对检查
- 缺失样本检查
- 损坏文件检查
- 尺寸不一致检查
- 训练/验证/测试集划分
- 输出数据检查报告

输出文件：

- `data/reports/data_check_report.csv`
- `data/reports/data_check_summary.json`
- `data/splits/train.txt`
- `data/splits/val.txt`
- `data/splits/test.txt`

如果你希望尺寸不一致样本直接排除，可使用：

```bash
python src/data_check.py --strict-size-match
```

## 7. 如果没有数据集，如何快速准备

本项目自带合成数据集生成脚本，可直接生成一套细长目标分割数据：

```bash
python src/prepare_demo_dataset.py --count 120 --image-size 512
```

生成后会自动写入：

- `data/images/`
- `data/masks/`
- `data/reports/`
- `data/splits/`

这一步非常适合：

- 首次跑通项目
- 演示训练、评估、推理流程
- 没有工业数据时先验证工程链路

## 8. 模型训练方法

### 8.1 U-Net 训练

```bash
python src/train.py --model unet --num-classes 1 --epochs 20 --batch-size 4 --learning-rate 0.001 --image-size 512
```

### 8.2 DeepLabV3 训练

```bash
python src/train.py --model deeplabv3 --num-classes 1 --epochs 20 --batch-size 2 --learning-rate 0.0005 --image-size 512
```

### 8.3 常用参数

- `--model`：`unet` / `deeplabv3` / `deeplabv3plus`
- `--num-classes`：二分类传 `1`，多分类传总类别数
- `--epochs`：训练轮数
- `--batch-size`：批大小
- `--learning-rate`：学习率
- `--image-size`：输入尺寸
- `--device`：`auto` / `cpu` / `cuda`
- `--num-workers`：Windows 下建议默认 `0`

### 8.4 训练输出

训练后会自动保存：

- 最优权重：`models/<experiment_name>/best.pth`
- 最新权重：`models/<experiment_name>/last.pth`
- 便捷入口权重：`models/best_unet.pth` 或 `models/best_deeplabv3.pth`
- 训练历史：`outputs/train/*_history.csv`
- 训练曲线：`outputs/train/*_curve.png`

## 9. 评估方法

运行：

```bash
python src/evaluate.py --weights models/best_unet.pth --model unet --num-classes 1
```

评估指标包括：

- IoU
- mIoU
- Dice
- Precision
- Recall

评估输出目录：

- `outputs/eval/metrics_summary.csv`
- `outputs/eval/metrics_summary.json`
- `outputs/eval/metrics_per_class.csv`
- `outputs/eval/pred_masks/`
- `outputs/eval/visualizations/`

## 10. 后处理测量方法

项目核心模块位于 `src/measure.py`，输入为分割掩膜，输出结构化测量结果。

支持指标：

- `area`：面积
- `perimeter`：周长
- `contour`：轮廓点
- `bbox_x / bbox_y / bbox_width / bbox_height`：外接矩形
- `major_axis_length`：长轴长度
- `minor_axis_length`：短轴长度
- `aspect_ratio`：长宽比
- `centroid_x / centroid_y`：质心
- `skeleton_length`：骨架长度 / 中心线近似长度

计算思路：

- 使用连通域提取目标实例
- 基于 `skimage.measure.regionprops` 计算面积、质心、长短轴等统计量
- 基于 `cv2.findContours` 计算轮廓和周长
- 基于 `skeletonize` 对细长目标做骨架化处理
- 将每个实例的测量结果存为字典和 DataFrame

单独测量某个掩膜：

```bash
python src/measure.py --mask-path outputs/infer/demo_mask.png --num-classes 1
```

## 11. 推理方法

### 11.1 单张图片推理

```bash
python src/infer.py --input data/images/sample_0001.png --weights models/best_unet.pth --model unet --num-classes 1
```

### 11.2 文件夹批量推理

```bash
python src/infer.py --input-dir data/images --weights models/best_unet.pth --model unet --num-classes 1
```

推理输出：

- `outputs/infer/*_mask.png`
- `outputs/measure/*_measurements.csv`
- `outputs/vis/*_overlay.png`
- `outputs/vis/*_summary.png`

## 12. 可视化展示说明

项目会自动输出以下可视化结果：

- 原图
- 分割掩膜
- 分割叠加图
- 含轮廓、外接框、长短轴、质心、关键文本的叠加图
- 三联图汇总视图

可视化中重点绘制：

- 轮廓 contour
- bounding box
- major axis / minor axis
- centroid
- area / length 等关键指标文本

## 13. Web Demo 启动方式

运行：

```bash
python app.py
```

浏览器访问：

```text
http://127.0.0.1:7860
```

Demo 支持：

- 上传图像
- 显示原图
- 显示分割掩膜
- 显示测量结果叠加图
- 显示测量结果表格

说明：

- 如果权重文件存在，Demo 会优先加载训练好的模型
- 如果权重不存在，Demo 会自动回退到启发式分割，便于先检查完整流程是否可运行

## 14. 如何替换成自己的数据集

只需要按以下步骤操作：

1. 将自己的图像放入 `data/images/`
2. 将对应 mask 放入 `data/masks/`
3. 保证图像和 mask 文件名一一对应
4. 二分类保持 mask 为单通道，前景值为 `1` 或 `255`
5. 多分类保持 mask 为单通道类别索引图，背景为 `0`
6. 运行数据检查：

```bash
python src/data_check.py
```

7. 启动训练：

```bash
python src/train.py --model unet --num-classes 1
```

如果你的目标存在真实尺度换算需求，例如 1 像素 = 0.02 mm，可以在测量阶段通过 `--pixel-scale` 扩展为物理单位输出。

## 15. 工程设计说明

### 15.1 为什么选 U-Net 和 DeepLabV3

- U-Net 结构清晰，适合讲解编码器-解码器与跳跃连接
- DeepLabV3 能体现空洞卷积和更强语义建模能力
- 两者组合适合校招/社招初中级岗位展示，既稳妥又容易讲清楚

### 15.2 为什么单独拆出测量模块

- 很多分割项目只停留在“分出来了”，缺少业务价值
- 本项目将掩膜进一步转化为面积、长度、轮廓等可落地指标
- 这能体现你不只是会训练模型，还能做业务闭环

### 15.3 为什么提供合成数据集脚本

- 保证项目从 0 到 1 可跑通
- 方便在没有工业数据的情况下快速验证 pipeline
- 面试时也可以演示“我考虑了项目复现问题和交付问题”

## 16. 本地运行步骤

### 16.1 创建虚拟环境

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 16.2 安装依赖

```bash
pip install -r requirements.txt
```

如果需要 GPU 版本 PyTorch，请优先参考 PyTorch 官方安装命令。

### 16.3 准备数据

如果没有自己的数据：

```bash
python src/prepare_demo_dataset.py --count 120 --image-size 512
```

### 16.4 启动训练

```bash
python src/train.py --model unet --num-classes 1 --epochs 10 --batch-size 4
```

### 16.5 启动评估

```bash
python src/evaluate.py --weights models/best_unet.pth --model unet --num-classes 1
```

### 16.6 启动推理

```bash
python src/infer.py --input data/images/sample_0001.png --weights models/best_unet.pth --model unet --num-classes 1
```

### 16.7 启动 Demo

```bash
python app.py
```
