# 零食目标检测与自动结算

目标：检测包装零食，识别类别并计数，根据自定义单价表计算总价。课程项目6已确认采用目标检测。

- `data/raw/`：原始数据；`data/annotations/`：标注；`data/processed/`：处理后的数据。
- `configs/`：数据集、训练及商品价格配置；`src/`：项目代码；`scripts/`：运行脚本。
- `notebooks/`：探索分析；`tests/`：测试；`outputs/`：模型和实验结果；`docs/`：设计与报告。

## RPC 检测模型

本机已构建 `outputs/rpc_yolo11n_init.pt`。它基于 Ultralytics YOLO11n 检测模型，复用 COCO 预训练参数，新商品分类层处于初始状态。默认模型索引 0～199 依次对应 RPC 商品 ID 1～200，以 `rpc_001` 至 `rpc_200` 表示。真实商品识别效果需要微调后评估。

在本项目目录中用 PowerShell 运行以下命令，可从本地基础权重重新构建模型。

```powershell
.\.venv\Scripts\python.exe src/rpc_model.py
```

确定商品子集后，可按指定顺序构建检测头。下面三个 ID 仅用于示例。

```powershell
.\.venv\Scripts\python.exe src/rpc_model.py --ids 2 18 51 --output outputs/rpc_subset_init.pt
```

在项目虚拟环境中可用 `YOLO("outputs/rpc_yolo11n_init.pt")` 加载模型，类名映射保存在 `model.names` 中。后续转换标注时，按此顺序将原始商品 ID 转为从 0 开始的模型索引。

环境采用 Python 3.12、PyTorch 2.6 和 Ultralytics 8.3.228。在新机器上，安装 PyTorch 和 `requirements.txt` 中的依赖，并将[官方 YOLO11n 权重](https://huggingface.co/Ultralytics/YOLO11/blob/main/yolo11n.pt)存为 `outputs/yolo11n-coco.pt` 即可重新构建。数据与许可见 [RPC 官方项目页](https://rpc-dataset.github.io/)。

## RPC 数据

原始图片和标注位于 `data/raw/`。`data/processed/rpc/data.yaml` 是 YOLO 数据集入口，`data/processed/rpc/products.json` 将模型类别索引关联到原始 RPC ID、中文商品名、条码及各划分的标注数量。

数据保留 RPC 官方划分。训练集是单件商品图，验证集和测试集是多件商品的结算场景。后续若补充多商品训练图片，请保留独立测试集。

如需重新生成，指定一个新的输出目录。

```powershell
python scripts/prepare_rpc.py --output data/processed/rpc_rebuilt
```

转换脚本优先为图片创建硬链接，系统限制时会复制图片。若使用硬链接，请将两处图片视为只读，因为它们共享文件内容。
