# 情绪识别方法研究

[课程报告](情绪识别方法研究报告.docx) 比较了线性 SVM、CNN、BiLSTM 和 Transformer 在 MELD 单句文本、RAVDESS 语音和歌唱、DEAP 和 DREAMER 脑电效价与唤醒度上的表现。[实验汇总](results/课设实验汇总.csv) 包含测试指标与逐次运行目录。DEAP 使用完整的 `dataset/archive(1).zip`，其中有 32 个受试者文件，DREAMER 使用 `dataset/archive.zip`。

## 安装

推荐使用 Python 3.10–3.12。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

下文的 `python` 指安装了上述依赖的解释器。可直接用 `.\.venv\Scripts\python.exe` 执行各命令。神经网络默认按 CUDA、XPU、CPU 的顺序选择设备。Intel 显卡使用支持 XPU 的 PyTorch 构建，NVIDIA 显卡使用与驱动兼容的 CUDA 构建。可先按 [Intel XPU 安装说明](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) 或 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 安装相应版本，再安装其余依赖。显式指定不可用的加速设备会提示错误。SVM 始终使用 CPU。

只运行 `--models svm` 时可安装 NumPy、SciPy、scikit-learn 和 Matplotlib，SVM 固定使用 CPU。

## 放置数据

把各压缩包或解压目录放入下表位置。支持 ZIP、TAR、TAR.GZ、TGZ、TAR.BZ2、TAR.XZ，可在压缩包内保留目录层级。若数据是分卷或压缩包里还有一层压缩包，请先解开外层。同一份数据保留压缩包或解压目录中的一份即可。也可以用 `--data` 指定一个或多个位置。

| 数据集 | 默认位置 | 所需文件 | 任务 |
| --- | --- | --- | --- |
| [RAVDESS](https://doi.org/10.5281/zenodo.1188976) | `dataset/ravdess/` | `Audio_Speech_Actors_01-24.zip`，或含 `03-01-…wav` 的演员目录 | 语音八分类，按演员分组 |
| RAVDESS 歌唱 | `dataset/` | `Audio_Song_Actors_01-24.zip` | 歌唱六分类，按演员分组 |
| [MELD](https://github.com/declare-lab/MELD/tree/master/data/MELD) | `dataset/meld/` | `train_sent_emo.csv`、`dev_sent_emo.csv`、`test_sent_emo.csv`，可以放在同一压缩包内 | 单句文本七分类，沿用官方三份划分 |
| [DEAP](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) | `dataset/deap/` | 官方预处理 Python 版 `data_preprocessed_python.zip` 中的 `s01.dat` 至 `s32.dat` | EEG 效价或唤醒度二分类，按受试者分组 |
| [DREAMER](https://doi.org/10.5281/zenodo.546113) | `dataset/dreamer/` | 原版 `DREAMER.mat`，可以放在压缩包内 | EEG 效价或唤醒度二分类，按受试者分组 |

只放在 `dataset/` 根目录时，程序也会识别名称为上述数据集开头的目录或压缩包，以及常见的 RAVDESS 语音包、MELD 标注 CSV 和 DEAP 预处理包。对其他命名使用 `--data`。MELD 的文本实验需要标注 CSV，原始视频包可以省略。正式记录实验结果时请核对 `run.json` 中的样本数，避免把缺少演员或受试者的子集当作完整数据集。

## 运行实验

```powershell
python main.py --dataset ravdess
python main.py --dataset ravdess-song
python main.py --dataset meld --models cnn lstm transformer --device xpu
python main.py --dataset meld --models cnn lstm transformer --device cuda
python main.py --dataset deap --data "dataset/archive(1).zip" --device xpu --target valence
python main.py --dataset deap --data "dataset/archive(1).zip" --device xpu --target arousal
python main.py --dataset dreamer --data dataset/archive.zip --target valence --device xpu
python main.py --dataset dreamer --data dataset/archive.zip --target arousal --device xpu
```

默认运行四种模型。可用下面的命令指定数据包、模型和随机种子：

```powershell
python main.py --dataset ravdess --data "dataset\Audio_Speech_Actors_01-24.zip" --models svm cnn --seed 42
```

默认种子为 42，批量大小为 64，深度模型最多训练 25 轮，验证集 Macro-F1 连续 5 轮无提升则提前停止。RAVDESS、DEAP 和 DREAMER 的分组划分约为 70%/15%/15%，且每个子集需要覆盖完整类别。EEG 的 `high` 对应评分严格高于量表中点，DEAP 为 5、DREAMER 为 3，其余归入 `low`。

## 结果与报告

每次运行创建一个独立目录 `results/<数据集>/<任务>/seed-<种子>-<随机后缀>/`。

- `run.json` 记录参数、环境版本、样本数及类别分布，`splits.csv` 记录样本所属划分和分组。
- `metrics.csv` 汇总测试集 Accuracy、Macro-F1、Weighted-F1、验证集最佳轮数和模型训练与推理用时。SVM 不使用验证集轮数。
- 各模型的分类明细、预测清单和混淆矩阵分别保存在 JSON、CSV 和 PNG 中，深度模型另有训练历史 CSV。

深度模型默认使用有效时间步的均值池化（`--pooling mean`），梯度范数上限为 1.0。`mean_max` 拼接均值和最大值。`last` 在 BiLSTM 上使用前向和后向最终隐状态，在 CNN 和 Transformer 上取最后一个有效时间步。复现报告主表的旧设置时分两次运行，保留各模型原来的池化方式：

```powershell
python main.py --dataset meld --models svm cnn transformer --device cpu --seed 42 --pooling mean --grad-clip 0
python main.py --dataset meld --models lstm --device cpu --seed 42 --pooling last --grad-clip 0
```

MELD 的 `--context-window 2` 加入同一划分、同一对话中最近两轮的说话人和文本。开启上下文时序列模型保留末尾 160 个词元，优先舍弃最早的上下文；单句模式保留开头 80 个词元。DEAP 和 DREAMER 可用 `--eeg-baseline` 减去当前试次基线窗口的平均对数相对频带功率。SVM 默认使用 `C=1`，启用 `--svm-tune` 后以验证集 Macro-F1 从 0.01、0.1、1、10 中选择，得分并列时优先使用 1。
 
报告中以测试集 Macro-F1 作为同一数据集、同一任务内的主要比较指标，并结合类别召回率和混淆矩阵解释差异。主基准实验在 `results/benchmark/` 下对 MELD 运行 3 个随机种子（17、42、73），其余 6 项任务运行 5 个随机种子（17、42、73、101、202），汇报均值和样本标准差（分母为 `n - 1`）。

消融实验结果保存在 `results/ablations/`，涵盖五项受控对照：默认类别加权与 `--unweighted`、RAVDESS 上 `--pooling last --grad-clip 0` 与默认 `--pooling mean --grad-clip 1.0`、MELD `--context-window 2`、DEAP/DREAMER `--eeg-baseline` 以及 `--svm-tune`；CPU 与 Intel Arc B580 XPU 计时对照保存在 `results/timing/`。

运行 `results/.report-work/make_figures.py` 可汇总全部实验生成 `results/课设实验汇总.csv` 与 `results/报告图/` 下的 6 张科研图表，运行 `results/.report-work/build.py` 与 `results/.report-work/render.ps1` 可更新目录并重新生成 [课程报告](情绪识别方法研究报告.docx)。




