# 多模态实验一：纯图像 DINOv2 噪声标签检测

## 结果

- 输入：441 张图、97 个标注类别；要求找出恰好 50 张错标并给出真实标签。
- 主结果：`outputs/noisy_labels.csv`（两列 `filename,predicted_true_label`，50 行数据，按文件名排序）。`outputs/noisy_labels.json` 是等价 JSON。
- 完整分数：`outputs/all_scores.csv`；运行摘要：`outputs/metrics.json`；可读诊断：`outputs/noisy_labels_with_context.json`。
- 新方案只使用最终加载的 DINOv2 纯视觉模型及其图像 logits，没有复用旧 CLIP 结果，也没有训练或微调。

## 方法（最终主结果）

1. 从原始 ZIP 内存读取 441 张真实图片；不修改、不解压覆盖原始输入。JSON 的实际字段是 `filename` 与 `annotation_cls`。
2. 冻结 `onnx-community/dinov2-small-imagenet1k-1-layer`（固定 revision，SHA256 见 `models/manifest.json`）。对每张图做原图与水平翻转两次前向，平均两次的 1000 维 ImageNet logits。预处理为短边 256、中心裁剪 224、ImageNet 均值方差归一化。
3. 从模型 `id2label` 中按本实验 97 个标注字符串精确匹配对应输出维度。这些字符串只用于找到“该图的标注类”和“其他候选类”对应的分类头；不按文件名前缀分组，不读取同组其他图的标注，不构造文本提示，不使用文本塔。
4. 对图片 i 的标注类 y_i，定义异常 margin：`max_{c != y_i} logit_i(c) - logit_i(y_i)`。margin 越大，图像模型越认为该图属于另一个类别。
5. 取 margin 最高的 50 张作为错标；若并列，用 margin 本身及行号做确定性排序。替换标签为：排除原标注后 logit 最大的类别。

这就是一个冻结的 ImageNet 分类器的标签一致性诊断；仍然是预训练视觉模型推理，不涉及目标数据训练。

### 关于 `visual_detect.py` 中的图邻居和原型

代码还保留了纯视觉特征（`embeddings.npy`，原图/翻转的 DINOv2 CLS 平均）上的留一 kNN 投票和锚点原型重评分，用于消融。**最终配置的融合权重为 (1,0,0)，标签权重也为 (1,0,0)**，所以最终主结果不使用 kNN、原型或锚点。`outputs/all_scores.csv` 的 `fusion_anomaly_rank` 因此等于 `rank_supervised`，其他列只是诊断分数。`anchors=298` 仍会计算并记录，但不影响筛选或替换标签。

### 方法选择声明（重要）

最初固定的是三路等权排名融合（分类器 margin + 留一邻居 + 原型），运行后拿**后验元数据一致性参照**诊断，得到检出 48/50、在 50 个报错上的真标签 47/50。该参照是对文件名九位 ImageNet 编号分组取组内唯一众数的后验启发式，不是人工金标；它只在预测冻结后由 `posthoc_metadata_audit.py` 读取，检测器不导入该模块。基于这次诊断，最终把方法简化为更简单且表现更好的分类器 margin 单证据。因此最终对这个参照的 50/50 是**后验一致性/健全性检查**，并且参照参与了方法选择，不能再当作独立无偏准确率；它也不是隐藏真值。详见 `REPORT.md`。

## 环境与运行

本机已有可复用的 Windows Python 3.12 环境 `solution/.venv-onnx`。在新的工作目录中，从 `solution` 运行：

```powershell
$py = '.\.venv-onnx\Scripts\python.exe'
& $py download_models.py                 # 已下载时也校验模型 SHA256
& $py extract_visual.py --batch-size 8 --threads 8
& $py visual_detect.py
& $py visual_stability.py
& $py posthoc_metadata_audit.py --write
& $py check_outputs.py
```

若没有虚拟环境，用 Python 3.12 创建并 `pip install -r requirements.txt`（Windows x64 CPU 版已固定）。`download_models.py` 从 `hf-mirror.com` 下载固定 revision 到 `models/` 并生成/核对 SHA256；不需要 GPU。全量特征提取在本机约 344 秒。模型权重共约 180 MB，不放进提交压缩包。

`check_outputs.py` 检查数量、标签、列名、边界顺序与缓存校验和，并在内存中重跑最终检测，逐字节比较 CSV/JSON/context/全量分数/metrics。`--no-rerun` 可只检查结构。`visual_stability.py` 是纯视觉稳定性诊断，不读取元数据审计。

## 文件

- `download_models.py`、`visual_runtime.py`、`extract_visual.py`：固定模型下载/校验、预处理、ZIP 图像读取与特征/ logits 提取。
- `visual_detect.py`：纯视觉证据、最终筛选与输出。
- `visual_stability.py`：单证据消融、原图/翻转一致性、备选等权融合的超参数稳定性。
- `posthoc_metadata_audit.py`：**仅评估**的后验启发式参照，不是检测器，也不是人工标注。
- `check_outputs.py`：交付物结构与逐字节可重复性验证。
- `models/`、`outputs/`：固定权重/校验清单与结果缓存。`.venv-onnx/` 是本地运行环境，不随提交材料打包。
