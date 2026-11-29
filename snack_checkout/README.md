# 零食目标检测与自动结算

目标：检测包装零食，识别类别并计数，根据自定义单价表计算总价。课程项目6已确认采用目标检测。

- `src/` 存放模型源码，`scripts/` 存放数据准备、训练和摄像头程序入口。
- `configs/` 存放商品类别与价格配置，`offline/` 存放离线安装脚本，`packaging/` 存放 Windows EXE 打包配置。
- `third_party/` 保留 CycleGAN 和 DPNet 的适配代码及许可证。
- `data/` 存放原始数据、标注和处理后的数据。模型权重、实验输出和 Windows EXE 位于 `outputs/`，旧实验产物归档在 `outputs/_archive/`。
- `docs/` 存放设计与报告，`notebooks/` 用于探索分析，`tests/` 用于测试。

## RPC 检测模型

Windows 单文件版位于 `outputs/rpc_checkout_release/RPC-Checkout.exe`。双击即可启动，内置 20 类和 200 类模型、对应商品目录和演示价目表，使用 CPU 推理。想修改价格时，将自定义的 `rpc_prices.json` 放到 EXE 同一目录，重启即可加载。

在 `snack_checkout` 目录下，使用已安装 PyInstaller 和 CPU 推理依赖的打包环境构建 EXE：

```powershell
.\outputs\.exe-build-venv\Scripts\python.exe -m PyInstaller --workpath outputs/.exe-build --distpath outputs/rpc_checkout_release packaging/rpc_checkout.spec
```

在 Windows 项目目录启动摄像头界面：

```powershell
.\.venv\Scripts\python.exe scripts/rpc_camera_gui.py
```

点击「开启摄像头」后，画面会显示商品框、中文名及置信度。右栏按当前帧显示数量、单价、小计和预计合计。核对后点击「结算当前画面」锁定画面和账单，再点击「新一单」恢复扫描。

`configs/rpc_prices.json` 提供 200 个 RPC 商品的演示单价，单位为人民币元。可以修改每项的 `price_cny` 后重启界面，或使用 `--prices` 指定另一份价目表。画面中有未定价商品时，界面会提示补价并禁用结算按钮。

「实时识别」旁的下拉框可选 20 类和 200 类模型。默认选择 20 类，可用 `--model 200` 指定 200 类。切换前请停止摄像头，已结算的账单可通过「新一单」解锁。Windows 源码版优先使用可用的 CUDA 显卡，可用 `--camera 1` 选择另一台摄像头，或用 `--device cpu` 指定 CPU。

20 类预设读取 `outputs/rpc20_syn_render_ft_synval/weights/best.pt`（第 1 轮权重）和 `data/processed/rpc20_syn/products.json`。200 类预设继续读取 `outputs/rpc_syn_45000/weights/best.pt` 和 `data/processed/rpc/products.json`。价格按商品的 RPC 编码关联。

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

## 生成 RPC Syn 训练图

优先使用 [DPNet 作者的合成器](https://github.com/ISRC-CAS/ACM-MM-2019-ACO/blob/master/toolboxes/synthesize_images.py)及[预生成掩码](https://drive.google.com/file/d/1B6Z72WRDOK1HMB2NrOaf5NTTqPiKnROK/view)。项目在 `third_party/dpnet/` 中保留了 MIT 许可和适配后的源码。适配只读取原尺寸 RPC 单品图片和 ZIP 内的掩码，并导出 YOLO 检测框。商品组合、按类别计算的遮罩面积筛选、缩放、旋转和摆放沿用 DPNet 的规则。默认使用浅灰背景，可通过 `--background` 指定空结算台照片。

本机的预生成掩码位于 `data/raw/rpc_dpnet/rpc_masks.zip`。要迁移生成工具，保留这个 ZIP 和 `data/raw/instances_train2019.json`。在 Windows 项目目录生成小样例：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_rpc_dpnet.py --count 16 --candidates-per-class 8 --output data/processed/rpc_syn_dpnet_preview
```

小样例限制每类参与筛选的候选掩码数。正式生成时省略 `--candidates-per-class`，让筛选使用全部掩码。脚本输出 `data.yaml`、`preview.jpg`、`summary.json` 和配对的图片、标签。验证集和测试集仍指向原 RPC 的对应划分。已有目录保持原样，重复运行时应指定新的 `--output`。

合成可使用 `--workers 8` 指定 8 个 CPU 进程。默认使用 4 个；每个进程单独打开掩码归档。真实图混合准备脚本同样支持 `--workers` 调整复制线程数。

DPNet 的 Render 流程使用 RPC 场景的 CycleGAN 生成器。拿到匹配的生成器权重或已渲染图片后，可以用 `scripts/prepare_rpc_render.py` 接入。传入 Syn 数据目录和输出图片目录即可生成 Syn+Render 配置：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_rpc_render.py --syn data/processed/rpc_syn_dpnet --rendered path/to/rendered/images
```

渲染图文件名需与源图对应，也支持 CycleGAN 的 `_fake` 或 `_fake_B` 后缀。导入默认放在 `data/processed/rpc_syn_render/`，加 `--render-only` 可只使用渲染图训练。沿用原框的前提是渲染保留画面构图和商品位置，允许等比例缩放，导入前应抽查框。若自行训练渲染器，使用独立的结算台照片作为目标域，避免把用于最终评估的图片用于生成器训练。

本地 GrabCut 版本作为备用对照。它参考 [RPC 的 Syn 流程](https://rpc-dataset.github.io/#4-proposed-baseline-method-on-the-rpc-dataset)和[社区复现实验记录](https://github.com/tongyuhome/rpc/blob/master/Recurring_experiment.md)，用 GrabCut 抠图，并按可见掩码更新框，默认每件商品最多被遮挡 50%。

在 Windows 项目目录运行下列命令会生成 1,000 张合成图，不会启动训练：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_rpc_syn.py --count 1000
```

GrabCut 版本输出放在 `data/processed/rpc_syn/`。可选 `--backgrounds` 指向自备的空结算台照片，`--include-single` 将原始单品图加入训练配置。后续对照实验可通过 `scripts/train_rpc.py --data` 指定对应的 YAML。

## Syn 与真实结算图混合数据集

`scripts/prepare_rpc_syn_real.py` 根据 `instances_val2019.json` 的难度字段，用固定种子 42 将 Easy、Medium、Hard 各拆为 1,600 张训练图和 400 张验证图。脚本把准备好的 Syn 图加入训练目录，保留原 RPC 的 24,000 张官方测试图作为测试入口。训练和验证的图片及标签复制到独立目录，避免与原 RPC 共用标签缓存。

```powershell
.\.venv\Scripts\python.exe scripts/prepare_rpc_syn_real.py --syn data/processed/rpc_syn_dpnet_preview
```

```bash
.venv-glm/bin/python scripts/prepare_rpc_syn_real.py --syn data/processed/rpc_syn_dpnet_preview
```

两条命令均在项目目录运行，默认输出 `data/processed/rpc_syn_real/`。其中 `split.json` 记录每档的文件名及 Syn 来源图片，`data.yaml` 可传给 `train_rpc.py --data`。当前 16 张 Syn 预览用于验证流程。扩充 Syn 后，把 `--syn` 改为正式数据目录，再通过 `--output` 指定一个新目录，种子保持 42 即可沿用同一划分。实验报告应注明真实训练图来自原官方验证集。

## 离线训练

### 训练 RPC Render 生成器

`scripts/rpc_cyclegan.py` 调用项目内的 [CycleGAN 官方实现](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/2a7afba2895d52556dd5dfe07e8555ef657ced6f)。A 域读取 `rpc_syn_dpnet` 的合成图，B 域使用种子 42 划出的 4,800 张真实训练图。1,200 张留出验证图和官方测试集不参与生成器训练。其他 Syn 批次可在 `prepare` 和 `render` 两步都指定同一个 `--syn`。

在服务器项目目录执行。示例中的 `--device 0` 需对应当时空闲的物理 GPU 编号。

```bash
.venv-glm/bin/python -m pip install --no-index --find-links offline/wheels dominate==2.9.1
.venv-glm/bin/python scripts/rpc_cyclegan.py prepare
.venv-glm/bin/python scripts/rpc_cyclegan.py train --device 0 --load-size 640 --crop-size 640 --batch 1 --foreground-weight 5 --epochs 10 --decay-epochs 10
.venv-glm/bin/python scripts/rpc_cyclegan.py render-manifest --images data/processed/rpc_syn_dpnet/images/train
.venv-glm/bin/python scripts/rpc_cyclegan.py render --device 0 --preserve-foreground
.venv-glm/bin/python scripts/prepare_rpc_render.py --rendered outputs/rpc_render_results/rpc_cyclegan/test_latest/images --eval-data data/processed/rpc_render_domains/eval.yaml
```

Windows 用 `.\.venv\Scripts\python.exe` 调用相同入口。渲染直接读取输入目录下的 `render_manifest.json`，也可用 `--manifest` 指定已有的 JSON 路径清单。输入图片有变化时，重新运行 `render-manifest` 更新清单。训练和渲染使用 640×640 整图。对 DPNet 默认浅灰背景的 Syn 图，`--foreground-weight` 在训练中惩罚商品前景像素的变化，`--preserve-foreground` 在推理时直接保留估计掩码内的输入像素，并羽化边缘。掩码由浅灰背景分离得到，应抽查浅色包装。生成器保存为 `outputs/rpc_render_checkpoints/rpc_cyclegan/latest_net_G_A.pth`。可先给 `render` 加 `--limit 12 --results outputs/rpc_render_preview` 抽查包装和边框，再执行整批渲染。数据准备阶段生成的 `eval.yaml` 会为 Syn+Render 保留独立的 1,200 张验证图和官方测试集。

### 训练 YOLO 检测器

本地和服务器使用同一个 `scripts/train_rpc.py`。通过 `--device` 指定 `nvidia-smi` 显示的物理 GPU 编号，默认为 0。脚本按 UUID 绑定该卡，因此 PyTorch 进程内会显示为 `cuda:0`。参数可通过 `--help` 查看。训练从 `outputs/rpc_yolo11n_init.pt` 开始，`offline/yolo11n.pt` 用于混合精度检查。

新任务可使用 `--weights` 指定初始权重，例如 `--weights outputs/rpc_a1002/weights/last.pt --data data/processed/rpc_syn_real/data.yaml`。这会建立新训练任务并重新初始化优化器。脚本会检查权重和数据集的类别映射一致。`--weights` 与用于接续旧任务的 `--resume` 不能同时使用。

在 Windows 项目目录中运行：

```powershell
.\.venv\Scripts\python.exe scripts/train_rpc.py
```

本地已有 Python 3.12 环境。若需要重建，可先创建 `.venv`，再运行 `powershell -ExecutionPolicy Bypass -File offline/install_windows.ps1`，从 `offline/windows-wheels/` 离线安装。

在服务器项目目录中运行：

```bash
bash offline/install_glm.sh
.venv-glm/bin/python scripts/train_rpc.py --device 4 --batch 32 --workers 4 --name rpc_a100
```

服务器优先复用 `/data/anaconda3/envs/glm` 的 PyTorch 和 CUDA 组件，安装脚本创建项目专用的 `.venv-glm` 并从本地 wheel 安装额外依赖。示例使用 GPU 4、batch 32 和 4 个数据加载进程。训练默认 50 轮并启用 AMP 和提前停止。运行前检查 GPU 占用，显存不足时调小 batch。数据按 `data/processed/rpc/` 保持原有布局。

训练中断后，可以从已有的 `weights/last.pt` 恢复最近保存的轮次和优化器状态。先确认原进程已经退出，然后在项目目录中执行：

```powershell
.\.venv\Scripts\python.exe scripts/train_rpc.py --device 0 --resume outputs/rpc_train/weights/last.pt
```

```bash
.venv-glm/bin/python scripts/train_rpc.py --device 4 --resume outputs/rpc_a100/weights/last.pt
```

将示例路径替换为实际运行目录。恢复时沿用检查点中的训练设置，可显式调整 `--device`、`--batch` 和 `--imgsz`。恢复会继续写入检查点所在的运行目录。迁移到另一台机器时，应复制整个运行目录以保留已有日志。每个 epoch 结束后才会保存断点。

`outputs/rpc_offline_linux.zip` 包含 Linux 离线依赖、权重及训练脚本，RPC 数据需另行部署到上述路径。
