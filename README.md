# 图像分割与目标测量系统

一个面向“计算机视觉工程师 / 视觉算法工程师”求职展示的完整 Python 项目。项目覆盖了从数据集检查、分割模型训练、模型评估，到分割后处理测量、结果可视化和 Gradio Web Demo 的完整闭环，适合作为简历项目、面试讲解项目和作品集项目。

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

## 17. 简历写法建议

写简历时，建议突出“完整闭环”和“业务价值”，不要只写“做了一个 U-Net”。

推荐写法：

- 从数据预处理、训练、评估到部署 Demo 的完整视觉分割项目
- 分割后进一步完成面积、轮廓、周长、长轴、骨架长度等测量分析
- 提升项目的工程完整度和业务落地感，而不是停留在论文复现

## 18. 面试讲解思路

推荐按以下顺序讲：

1. 先说业务目标：不仅要分割目标，还要把掩膜转成可用的测量指标
2. 再说数据部分：如何做数据检查、配对和划分
3. 再说模型部分：为什么选 U-Net / DeepLabV3
4. 再说评估指标：IoU、Dice、Precision、Recall
5. 再说后处理重点：轮廓、外接框、长短轴、骨架长度
6. 最后说工程落地：命令行脚本、输出目录、Gradio Demo

## 19. 3 条适合写进简历的项目描述

### 描述 1

独立完成图像分割与目标测量系统的设计与实现，基于 U-Net / DeepLabV3 构建细粒度目标分割模型，并实现数据检查、训练、评估、推理与 Web Demo 的完整工程闭环。

### 描述 2

针对分割结果设计后处理测量模块，支持面积、周长、轮廓、外接框、长轴、短轴、质心及骨架长度等几何指标提取，将分割结果进一步转化为可解释的结构化分析结果。

### 描述 3

使用 Python、PyTorch、OpenCV、scikit-image 和 Gradio 搭建可运行视觉项目，支持单图/批量推理、可视化叠加展示和测量结果导出，具备较强的工程展示与面试演示价值。

## 20. 1 分钟项目介绍口述稿

“这个项目是我自己从 0 到 1 做的一个图像分割与目标测量系统，主要想解决的不只是把目标分出来，而是把分割结果进一步转化成可量化的业务指标。项目整体包含五部分：第一是数据集检查和划分，我做了图像与 mask 的配对检查、损坏文件检测和数据报告；第二是分割模型训练，支持 U-Net 和 DeepLabV3；第三是模型评估，输出 IoU、Dice、Precision、Recall 等指标；第四是后处理测量，这是我重点实现的部分，基于掩膜提取面积、周长、外接框、长短轴、质心和骨架长度；第五是 Gradio Demo，可以直接上传图片看到分割结果和测量表。这个项目比较能体现我在视觉算法、后处理分析和工程化实现上的综合能力。” 

## 21. 面试官可能追问的 10 个问题及回答要点

### 1. 为什么这个项目不只做分割，还要做测量？

回答要点：

- 真实业务里，分割本身通常只是中间结果
- 更重要的是把掩膜转成可用指标，比如面积、长度、缺陷尺寸
- 这样更贴近工业视觉和业务场景

### 2. 为什么选择 U-Net？

回答要点：

- 结构直观，适合中小规模数据集
- 编码器-解码器 + skip connection 对像素级任务很有效
- 容易训练、容易讲清楚

### 3. 为什么还要支持 DeepLabV3？

回答要点：

- 想展示不仅会基础模型，也了解更强的语义分割结构
- DeepLabV3 的空洞卷积对大感受野建模更有帮助
- 便于后续做模型对比实验

### 4. IoU 和 Dice 的区别是什么？

回答要点：

- 两者都衡量预测区域和真实区域重叠程度
- Dice 对小目标通常更敏感
- IoU 更常见于标准 benchmark，对交并关系更直观

### 5. 为什么要做数据检查模块？

回答要点：

- 很多训练异常都不是模型问题，而是数据问题
- 缺失 mask、损坏图片、尺寸不匹配都会影响训练
- 单独做检查模块可以减少无效调参时间

### 6. 骨架长度是怎么计算的？

回答要点：

- 先对目标掩膜做 skeletonize 骨架化
- 再统计骨架像素之间的连通长度
- 对细长目标来说，它比简单外接框长度更稳定

### 7. 长轴和短轴是怎么来的？

回答要点：

- 使用 `skimage.measure.regionprops`
- 它会根据目标区域的二阶矩拟合等效椭圆
- 再得到 major axis 和 minor axis

### 8. 如果换成多分类数据，需要改哪些地方？

回答要点：

- 把 `num_classes` 改成总类别数
- 保证 mask 是单通道类别索引图
- 训练损失会自动切到 CrossEntropy + Dice
- 测量模块会按类别分别处理连通域

### 9. 如果工业现场要求真实物理尺寸怎么办？

回答要点：

- 增加像素到毫米的标定系数
- 在测量模块中将面积和长度按比例换算
- 可以进一步结合相机标定参数做更准确测量

### 10. 这个项目下一步怎么扩展？

回答要点：

- 接入 YOLOv8-Seg 或 SAM 做更强分割
- 增加 Albumentations 做更丰富增强
- 增加 ONNX / FastAPI 部署
- 引入真实工业数据和误差分析体系

## 22. 适合面试时强调的关键词

- Segmentation Pipeline
- Post-processing
- Geometric Measurement
- Fine-grained Target
- U-Net / DeepLabV3
- Skeleton Length
- Visualization
- Gradio Demo
- End-to-End Engineering

## 23. 补充说明

- 当前版本优先保证“能运行、能展示、能讲清楚”
- 代码结构尽量工程化，但没有做过度复杂设计，适合校招/应届项目展示
- DeepLabV3Plus 在本项目中以 `deeplabv3plus` 别名兼容到 `torchvision` 的 `DeepLabV3`，便于第一版先稳定跑通
- 后续如果你想继续升级，我建议的方向是：
  - 加配置系统
  - 加日志系统
  - 加多模型对比表
  - 加更真实的工业测量标定流程
