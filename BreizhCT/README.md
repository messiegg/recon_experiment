# BreizhCT Current-Data Training

本目录是 BreizhCT 在当前本地公开数据上的重训入口，不使用 BreizhCT 官方输出 checkpoint。代码编辑在本地挂载目录完成，预处理和训练在服务器 `sj200` 上运行。

## 数据与边界

当前配置读取：

```bash
/18T/HRA/ct/data/synthrad2025_cbct/origin
```

准备脚本会扫描当前存在的公开 Task 2 病例，并生成 `runs/public_training` 工作区。当前数据是 774 例：AB 256、HN 260、TH 258。官方 split 中缺失的 181 例全部来自 Center D，因此本目录复现的是“当前公开数据上的 BreizhCT 训练流程”，不是官方发布 checkpoint 的完整训练数据复刻。

本地原始数据没有 `IMPACT.itk.txt` 和 `elastic.itk.txt`，准备脚本会写入显式 identity transform，让公开 `KonfAI/Data.py` 的训练预处理完整跑通。这个处理会写在 `reports/breizhct_public_training_reproduction.md` 中。

`IMPACTSynth` loss 使用一个固定特征模型。它不是 BreizhCT 的输出 checkpoint。公开 BreizhCT 配置写的是 `SAM2.1/Small_3_Layers.pt`，但当前公开的 `VBoussot/impact-torchscript-models` 仓库没有这个文件；本目录使用当前公开存在的 `SAM2.1/SAM2.1_Small.pt`，并缓存到 `runs/public_training/hf_cache`。

当前 `synthrad2025-official` 环境里的 TotalSegmentator 2.14.0 会导入旧 nnU-Net v2 模块名
`nnunetv2.training.dataloading.data_loader`，而本地可编辑安装的 nnU-Net v2.5 只提供
`base_data_loader.py`、`data_loader_2d.py` 和 `data_loader_3d.py`。`scripts/11_run_breizhct_public_preprocess.sh`
会通过文件形式的 Python 入口调用预处理，并在调用 TotalSegmentator 前注册一个兼容别名。文件入口是必要的，
因为 TotalSegmentator/nnU-Net 预处理会启动多进程 worker，不能从 `python -` 的 stdin 主程序可靠重入。
该兼容入口只用于预处理导入兼容，不改变 BreizhCT 的数据、训练配置、模型或 loss。

如果当前环境把 `nnunetv2` 可编辑安装成 `nnUNet_translation`，TotalSegmentator 的 body 模型会因为类别数不匹配而无法加载。
此时可在工作区准备一个只给预处理使用的原版 nnU-Net overlay：

```bash
mkdir -p runs/public_training/nnunetv2_totalseg_overlay
python -m pip install --no-deps --target runs/public_training/nnunetv2_totalseg_overlay nnunetv2==2.5.2
```

`tools/run_breizhct_public_preprocess.py` 会在 overlay 存在时优先使用它；没有 overlay 时仍按当前环境默认 `nnunetv2` 运行。

KonfAI 的 `IMPACTSynth` loss 会从 CT target 的图像 metadata 中读取 `Min`/`Max` 和
`ImageMin`/`ImageMax`/`ImageMean`/`ImageStd`。本目录的 `Data.py` 会在预处理写出 CT/CBCT 图像时带上这些属性。
如果已有预处理目录来自旧脚本，可不重跑 TotalSegmentator，直接补 CT target metadata：

```bash
python tools/annotate_breizhct_image_attributes.py \
  --dataset-root runs/public_training/Dataset/Train/Task_2
```

## 目录

- `configs/paths.yaml`: 当前数据路径、官方 BreizhCT 源码路径、GPU 配置。
- `third_party/Synthrad2025_Task_2`: 从已有复现目录搬过来的公开 BreizhCT 仓库代码。
- `tools/prepare_breizhct_public_training.py`: 当前数据 staging、split 过滤、配置重写和报告生成。
- `scripts/10_prepare_breizhct_public_training.sh`: 生成训练工作区。
- `scripts/10b_cache_breizhct_impact_model.sh`: 缓存 IMPACTSynth 固定特征模型。
- `scripts/11_run_breizhct_public_preprocess.sh`: 调用官方 `Data.py` 做训练数据预处理。
- `scripts/12_train_breizhct_public_phase1.sh`: Phase 1 五折训练入口。
- `scripts/13_train_breizhct_public_phase2.sh`: Phase 2 AB-TH/HN fine-tuning 入口。
- `scripts/14_train_breizhct_public_all.sh`: 顺序跑五折 Phase 1 和 Phase 2。

## 运行

在服务器侧：

```bash
ssh sj200
cd /18T/HRA/ct/recon_experimient/BreizhCT
source /18T/envs/synthrad2025-official/bin/activate
```

准备工作区和固定特征模型 cache：

```bash
bash scripts/10_prepare_breizhct_public_training.sh
bash scripts/10b_cache_breizhct_impact_model.sh
```

运行官方训练数据预处理：

```bash
bash scripts/11_run_breizhct_public_preprocess.sh
```

预处理输出：

```bash
runs/public_training/Dataset/Train/Task_2
```

如果要重跑预处理，脚本不会直接删除旧目录。必须显式指定：

```bash
BREIZHCT_PUBLIC_PREPROCESS_OVERWRITE=1 bash scripts/11_run_breizhct_public_preprocess.sh
```

旧目录会移动到 `runs/public_training/_delete_staging/...`。

训练单折：

```bash
bash scripts/12_train_breizhct_public_phase1.sh 0
bash scripts/13_train_breizhct_public_phase2.sh 0 both
```

训练五折：

```bash
BREIZHCT_PUBLIC_FOLDS="0 1 2 3 4" bash scripts/14_train_breizhct_public_all.sh
```

只检查 KonfAI 命令而不真正训练：

```bash
BREIZHCT_PUBLIC_DRY_RUN=1 bash scripts/12_train_breizhct_public_phase1.sh 0
BREIZHCT_PUBLIC_DRY_RUN=1 bash scripts/13_train_breizhct_public_phase2.sh 0 both
```

## 输出

- `reports/breizhct_public_training_reproduction.md`
- `runs/public_training/manifests/public_training_cases.csv`
- `runs/public_training/public_training_summary.json`
- `runs/public_training/KonfAI/Plan_Public`
- `runs/public_training/logs`
- `runs/public_training/Checkpoints/Public/...`

## 验证

本地轻量检查：

```bash
python -m unittest tests/test_prepare_breizhct_public_training.py -v
python -m py_compile tools/prepare_breizhct_public_training.py
python -m py_compile tools/nnunet_compat.py
python -m py_compile tools/run_breizhct_public_preprocess.py
python -m py_compile tools/annotate_breizhct_image_attributes.py
bash -n scripts/common.sh scripts/10_prepare_breizhct_public_training.sh scripts/10b_cache_breizhct_impact_model.sh scripts/11_run_breizhct_public_preprocess.sh scripts/12_train_breizhct_public_phase1.sh scripts/13_train_breizhct_public_phase2.sh scripts/14_train_breizhct_public_all.sh
```
