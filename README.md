# 多模态课程作业：Local Multimodal Research Library

本仓库包含多模态课程的两个实验：

- **实验1（纯图像 DINOv2 噪声标签检测）**：交付包含 [REPORT.md](experiment1/REPORT.md)、[code.zip](experiment1/code.zip) 和已解压的 [code/multimodal_lab1/](experiment1/code/multimodal_lab1/)；使用说明和结果见 [experiment1/code/multimodal_lab1/README.md](experiment1/code/multimodal_lab1/README.md)。
- **实验2（本目录，入口 [main.py](main.py)）**：本地 AI 文献与图像管理助手。用自然语言找论文，按主题自动归档 PDF，用一句话找图片。下文主要说明实验2。

所有推理都在本地完成：下载一次固定版本的 ONNX 模型和数据集后，检索与归档都不需要云端 API。项目入口是根目录的 [main.py](main.py)。

| 最终索引（真实运行） | |
| --- | ---: |
| 论文 PDF | 50 |
| 文本块 chunks | 10,576 |
| 图像 | 128 |
| SQLite 索引大小 | 39.96 MiB |

## 核心功能

- **论文语义检索**：把 PDF 按页抽取、切块并嵌入，按自然语言查询返回最相关的论文、余弦相似度、命中页码、原文章节片段和文件路径；`--files-only` 只输出相关文件列表。
- **多模态以文搜图**：用 CLIP ViT-B/32 图像向量与多语言 CLIP 文本向量对齐，返回按相似度排序的图片路径、分数和尺寸。
- **增量索引**：按文件大小与修改时间跳过未变化文件；`--force` 可重建。支持 `--json` 和 `--quiet`。
- **单篇主题归档**：`add_paper` 对任意主题列表评分，选择最高分的主题，把 PDF 移入该主题文件夹并同步索引。
- **批量扫描归档**：`organize_papers` 索引目录下全部 PDF，逐篇分入主题子目录；`--dry-run` 只展示方案不移动文件，重复运行不会重复搬动。
- **本地持久化**：SQLite 数据库 + float32 向量 BLOB；不需要单独启动数据库服务。

## 环境与安装

### 环境要求

- 实测环境：Windows（NT 10.0.26300）、Python 3.12.14、CPU 推理。Windows 是最直接的复现路径；其他系统需自行确认字体和路径。
- 建议 Python 3.10+ 与 8 GB 内存，64 位。代码使用现代 Python 类型标注，未在 3.8/3.9 上测试。
- 磁盘预留约 3 GB：ONNX 模型合计约 1.29 GiB，50 篇 PDF 约 569 MiB，另有 COCO128 压缩包约 7 MB、索引约 40 MiB 和 Python 依赖。
- 运行检索/归档不需要 GPU；本实现使用 `onnxruntime` 的 CPU provider。
- 仅在第一次下载模型与数据时需要互联网。模型从 hf-mirror 镜像下载，数据集来自 arXiv 与 Ultralytics 的 COCO128 发布包。

### 1. 安装 Python 依赖

~~~powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
~~~

也可以先在 PowerShell 执行 `.venv/Scripts/Activate.ps1`，再直接用 `python`。下文统一写 `.venv/Scripts/python.exe`，不激活虚拟环境也能原样运行。macOS/Linux 对应：

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

[requirements.txt](requirements.txt) 固定了验证过的版本：`numpy==2.0.2`、`onnxruntime==1.20.1`、`tokenizers==0.20.3`、`Pillow==11.0.0`、`pypdf==6.21.4`、`certifi==2026.11.20`。

### 2. 下载模型（约 1.29 GiB）

~~~powershell
.venv/Scripts/python.exe scripts/download_models.py
~~~

脚本按 [scripts/model_manifest.json](scripts/model_manifest.json) 中固定的 Hugging Face revision、文件大小和 SHA-256 下载并校验，支持断点续传和 `.part` 临时文件。只要某一个模型时可用可重复的 `--only`：

~~~powershell
.venv/Scripts/python.exe scripts/download_models.py --only e5-multilingual-small
~~~

模型放默认的 `models/`（已 `.gitignore`），包括：

| 本地目录 | 来源 | 职责 | 模型文件 |
| --- | --- | --- | ---: |
| e5-multilingual-small | intfloat/multilingual-e5-small | 论文/主题向量（384 维） | 464.8 MiB |
| clip-vit-base-patch32-vision | Xenova/clip-vit-base-patch32 | CLIP 图像塔（512 维） | 335.4 MiB |
| clip-vit-base-patch32-text-multilingual | sentence-transformers/clip-ViT-B-32-multilingual-v1 | CLIP 多语言文本塔（512 维） | 517.5 MiB |

### 3. 下载课程数据（50 篇 PDF + COCO128）

~~~powershell
.venv/Scripts/python.exe scripts/download_dataset.py --workers 4
~~~

- 论文：manifest 的 50 条 arXiv 链接（Experiment2 附录）保存为 `data/papers/<arxiv-id>.pdf`，合计 569.3 MiB。
- 图像：下载 COCO128 的 zip 到 `data/archives/coco128.zip`，只提取其中 `coco128/images/train2017/` 的 128 张图到 `data/images/`；同包的 `labels/train2017/*.txt` 留给评估脚本读取 COCO 类别标签，不做训练。
- 可选参数：`--only-papers`、`--only-images`、`--paper-ids 1512.03385 1706.03762`、`--workers N`。
- 上游偶发超时或 HTTP 406；脚本保留 `.part` 并可重试。遇到限流时用 `--workers 1`，等一会再运行同一条命令。数据和模型均不提交到 Git。

### 4. 建立索引

~~~powershell
.venv/Scripts/python.exe main.py index_papers data/papers
.venv/Scripts/python.exe main.py index_images data/images
.venv/Scripts/python.exe main.py stats
~~~

本机全量结果（最终真实运行）：

~~~text
Papers: 50 | chunks: 10576 | images: 128 | index size: 39.96 MiB
Index: <project>/.mma/index.sqlite
~~~

第一次索引会加载模型并对 1 万余文本块做 CPU 推理，需要等几分钟；再次运行只会处理新增/改动文件。索引默认保存到 `.mma/index.sqlite`。所有子命令都接受 `--index-dir DIR`、`--models-dir DIR`、`--quiet`、`--json`（`--json` 将进度写到 stderr，便于管道处理）；这些选项可以放在子命令后。

## 使用说明

### 1. 索引论文与图片

~~~powershell
.venv/Scripts/python.exe main.py index_papers data/papers
.venv/Scripts/python.exe main.py index_papers data/papers --force --json
.venv/Scripts/python.exe main.py index_images data/images
.venv/Scripts/python.exe main.py index_images data/images --force
~~~

`index_papers` 递归发现 `.pdf`，逐页抽取文本并按页切块，无法抽取文本的 PDF（例如扫描件）记为失败而不写空索引；其他文件继续。`index_images` 递归发现 `jpg/jpeg/png/webp/bmp/tif/tiff/gif`，用 Pillow 按 EXIF 方向转正、转 RGB 后嵌入。失败会在报告里计数，命令对应返回码 1；`--force` 强制重算。

### 2. 语义搜索论文

~~~powershell
.venv/Scripts/python.exe main.py search_paper "one pass object detector predicts bounding boxes and class labels" --top-k 5
~~~

真实返回的第一条（真实 Windows Terminal 截图见下）：

~~~text
1. score=0.8843  page 5/10  You Only Look Once: Unified, Real-Time Object Detection
   <project>/data/papers/1506.02640.pdf
   ...work is similar in design to work on grasp detection by Redmon et al [27]. ...
~~~

其后四条依次为 0.8827 DETR、0.8811 SAM 3、0.8810 Mask R-CNN、0.8730 ResNet。每条结果包含标题、PDF 路径、1-based 页码和最相关的文本块摘录。`score` 是归一化向量的余弦相似度，不是概率，只用于同一个索引内的排序。

只要文件列表（每行一个路径，可直接管道给其他程序）：

~~~powershell
.venv/Scripts/python.exe main.py search_paper "detectors for objects" --files-only --top-k 3
~~~

`--json` 输出包含 `query` 与 `results`；`--files-only --json` 输出 `{query, files: [...]}`。

![论文语义检索：真实 Windows Terminal 窗口截图](docs/screenshots/01-paper-search.png)

### 3. 以文搜图

~~~powershell
.venv/Scripts/python.exe main.py search_image "a photo of a dog" --top-k 5
~~~

真实输出（节选）：

~~~text
1. score=0.2781  638x640  <project>/data/images/000000000400.jpg
2. score=0.2653  500x495  <project>/data/images/000000000490.jpg
3. score=0.2627  640x480  <project>/data/images/000000000307.jpg
4. score=0.2625  473x500  <project>/data/images/000000000581.jpg
5. score=0.2614  640x426  <project>/data/images/000000000074.jpg
~~~

图片是 COCO128 训练集子集。上面前五张均已目视核对能看到狗。支持 `--files-only` 和 `--json`；JSON 中每项含 `path`、`score`、`width`、`height`。

![以文搜图：真实 Windows Terminal 输出中的 Top-5 路径、分数与尺寸](docs/screenshots/02-image-search.png)

### 4. 给单篇 PDF 自动归类并移动

~~~powershell
.venv/Scripts/python.exe main.py add_paper data/inbox/my-paper.pdf --topics "Computer Vision,Natural Language Processing,Generative Models"
~~~

如果只想先看看会归到哪一类，加 `--dry-run`。真实执行时会把 PDF 移动到原目录下的最高分主题子文件夹，并更新索引里的路径。下面是一次真实演示：为不弄乱主数据，副本放在独立目录并用独立索引：

~~~powershell
.venv/Scripts/python.exe main.py --index-dir .tmp/addshot2 --quiet add_paper data/addshot/inbox/GAN-intro.pdf --topics "Generative Models,Natural Language Processing,Reinforcement Learning"
~~~

~~~text
Topic ranking:
  0.8492  Generative Models
  0.8339  Natural Language Processing
  0.8285  Reinforcement Learning
Moved to: .../data/addshot/inbox/Generative Models/GAN-intro.pdf
~~~

目标名冲突（或索引已有另一个同名位置）时自动使用 `姓名 (2).pdf` 形式；若已在正确目录则不重复移动。主题名可以是任意短语，目录名会清洗 Windows 非法字符；中文主题名也会作为普通文本参与排序。分数高只代表这个自定义主题与原型的语义接近，不是分类概率。

![add_paper：真实 Windows Terminal 输出中的主题分数与移动结果](docs/screenshots/03-add-paper.png)

### 5. 批量主题归档

先只读试运行，强烈建议任何真实批量移动之前都先做这一步：

~~~powershell
.venv/Scripts/python.exe main.py organize_papers data/papers --topics "Computer Vision,Natural Language Processing,Multimodal Learning,Generative Models,Reinforcement Learning" --dry-run
~~~

真实运行会递归索引该目录的 PDF，然后按最高分主题移动到 `目录/主题名/`。下表是我们在一个**单独复制的 10 篇演示目录**上真实执行后的目录（不是全量 50 篇）：

~~~text
data/organize_shot/
  Computer Vision/         1506.02640.pdf  1512.03385.pdf
  Generative Models/       2006.11239.pdf  2112.10752.pdf
  Multimodal Learning/     2103.00020.pdf  2303.15343.pdf
  Natural Language Processing/  1706.03762.pdf  1810.04805.pdf
  Reinforcement Learning/  1707.06347.pdf  1801.01290.pdf
~~~

为了不重复计算相同 PDF 的嵌入，`.tmp/organize-shot-index` 由先前真实编码这 10 篇得到的独立索引复制而来，并把其中记录的路径重绑到新的扁平目录 `data/organize_shot/`；文件大小与 mtime 和索引记录一致，所以截图里是 `Papers: 10 | moved: 10 | already in place: 0 | newly indexed: 0 | failures: 0`。五类各 2 篇。再次运行是 `moved: 0, already in place: 10`，验证幂等性。10 篇是为演示流程人为挑选的清晰例子，不能拿来计算分类准确率。主索引 `.mma` 与主数据 `data/papers` 没有被改动或移动。

![organize_papers：真实 Windows Terminal 输出及实际归档后的目录树](docs/screenshots/04-organize-demo.png)

同一命令在全量 50 篇上只做了 `--dry-run`：

~~~text
Papers: 50 | moved: 0 | already in place: 0 | newly indexed: 0 | failures: 0
  Computer Vision: 5
  Natural Language Processing: 11
  Multimodal Learning: 16
  Generative Models: 13
  Reinforcement Learning: 5
Dry run only: no files were moved.
~~~

这个零样本启发式结果有明显错分，所以没有对全量原始数据执行真实移动。例如 DETR 被分到 NLP、SAM 被分到 Generative Models、MAE 被分到 Multimodal Learning、RT-2 等具身模型被分到 Multimodal Learning，而 "Robotics" 主题试跑得到 0 票，最终没有采用。详细分析见 [docs/REPORT.pdf](docs/REPORT.pdf)。

![全量 50 篇的真实 Windows Terminal dry-run 截图（仅计算，不移动）](docs/screenshots/05-organize-full-dryrun.png)

### 6. 查看索引统计

~~~powershell
.venv/Scripts/python.exe main.py stats
.venv/Scripts/python.exe main.py stats --json
~~~

![最终索引统计：真实 Windows Terminal 窗口截图](docs/screenshots/06-index-stats.png)

### 7. 通用参数与 JSON 管道

~~~powershell
.venv/Scripts/python.exe main.py --index-dir .tmp/my-index --models-dir models search_paper "attention" --json --top-k 3
~~~

- `--top-k N`：正整数，默认 5。论文按每篇最高分 chunk 只返回一次，因此结果是 N 篇不同论文。
- `--files-only`：只打印路径，每行一个。
- `--json`：机器可读输出；进度信息转到 stderr。
- `--quiet`：隐藏进度。
- `--index-dir DIR`：SQLite 存放目录，默认 `.mma`。
- `--models-dir DIR`：ONNX 模型根目录，默认 `models`。

## 技术选型

| 环节 | 选择 | 说明 |
| --- | --- | --- |
| 论文文本模型 | `intfloat/multilingual-e5-small`，384 维 | 多语言语义嵌入；文档与查询使用对应前缀，L2 归一化；适合中英文查询和短主题。 |
| 图像塔 | CLIP ViT-B/32 `vision_model.onnx`，512 维 | 每张图嵌入为 `image_embeds`，L2 归一化。 |
| 图片查询文本塔 | `clip-ViT-B-32-multilingual-v1`，512 维 | DistilBERT 语义特征，使用 attention mask 做均值池化并经过 768→512 的投影，与 CLIP 图像塔共用对齐空间。 |
| 推理运行时 | ONNX Runtime 1.20.1（CPU）+ tokenizers | 不需要 PyTorch/CUDA 运行库；模型与分词器版本固定。 |
| 文本提取和切块 | pypdf + 自定义分页 | 保留 1-based 页码；每页约 700 字符的窗口，120 字符重叠，在句子/空白边界收尾。 |
| PDF 标题 | manifest 已知标题 → PDF 元数据 → 首页前几行 → 文件名 | 标题仅用于展示；检索以正文向量为准。 |
| 存储 | SQLite（标准库 `sqlite3`） | `papers`、`paper_chunks`、`images` 三表；向量为 float32 BLOB；外键删除级联；不需要单独服务。 |
| 相似度计算 | NumPy 矩阵点积（即 L2 归一化后的余弦） | 数据量只有 10,576 chunks / 128 images，暴力全量点积足够快、结果确定，也便于本地复现。 |
| 图片处理 | Pillow 11 | EXIF transpose、转 RGB、尺寸检查；按 manifest 预处理配置缩放/归一化。 |
| 自动主题归档 | 零样本嵌入原型 + 启发式聚合 | 每个主题先用多语言同义词提示扩展再嵌入。每 chunk 与主题算相似度，论文得分为 0.55 × 最强 3 个 chunk 的均值 + 0.45 × 全部 chunk 均值；没有训练分类器。 |

流水线示意：

~~~text
PDF → pypdf 逐页文本 → 700 字/120 重叠的 chunk → E5 → SQLite
query → E5 → 与 chunks 余弦相似度 → 每篇最佳 chunk → Top-k + 页码/片段
image → CLIP 图像塔 → 512 维 L2 → SQLite
text query → 多语言 CLIP 文本塔 → 512 维 L2 → 与全部图片相似度排序
主题短语(+同义词提示) → E5 → 与 chunks 比较 → 加权分数 → 主题文件夹
~~~

**为什么不用 ChromaDB？** 课程说明把 ChromaDB 作为建议选项而不是硬性要求。这个规模的数组可全部装进内存，用 SQLite BLOB + NumPy 只增加一项基础依赖，也避免了数据库服务或向量库版本差异。**为什么只跑 CPU？** 模型都以 ONNX 形式提供，CPU provider 能在不依赖 GPU 的笔记本上复现。**为什么零样本主题？** 课程没有给带标注的训练集，且主题可由用户任意给出；启发式不需要训练即可工作，但准确度有限，见下节。

## 真实运行结果与评估

完整机器可读结果与逐条细节在 [docs/evaluation.json](docs/evaluation.json)，由 [scripts/evaluate.py](scripts/evaluate.py) 基于同一份 `.mma/index.sqlite` 生成。没有手工改过任何分数。

### 索引和测试

| 检查 | 结果 |
| --- | ---: |
| 已索引论文 / chunks / 图像 | 50 / 10,576 / 128 |
| 索引大小 | 41,906,176 B（39.96 MiB） |
| 论文 PDF 实际总量 | 50 个文件，569.3 MiB |
| 单元测试 | 25 个通过（`python -m unittest discover -s tests -v`） |
| 依赖一致性 | `pip check`：No broken requirements found |

### 论文检索：标题保持性检查与手写改写

| 查询类型 | hit@1 | hit@5 | 如何理解 |
| --- | ---: | ---: | --- |
| 用 50 篇原文标题本身检索 | 45/50（90.0%） | 50/50（100%） | **索引/检索 sanity check**，标题本来就在正文中，不是泛化基准。 |
| 20 条作者手写的自然语言改写 | 20/20 | 20/20 | 小型 smoke test，查询和期望 ID 都是本项目自己写的，**不是 held-out，也不能证明普遍效果**。 |

标题检验未排第一的 5 篇（原论文 → 实际 Top-1）：ViT → V-JEPA 2.1；Attention Is All You Need → Sentence-BERT；Llama 3 → V-JEPA 2；Qwen3 → Qwen3-VL；RT-2 → OpenVLA。这些错误说明字面相似不是语义相关的同义词，也提示该指标不能当作论文推荐的准确率。手写改写的小样本结果看起来乐观，不应外推。

### 图像：COCO 类别零样本的一致性检查

把 COCO80 类别名做成 80 个提示 `a photo of a <class>`，对 128 张图用同一套 CLIP 相似度匹配；按 COCO128 标注里的同 stem 类别判断命中：Top-1 预测类别在图的框标签中即为命中；Top-5 的五个预测类别中有任一在标签中即为 Top-5 命中。

| 指标 | 结果 |
| --- | ---: |
| 索引图像 | 128 |
| 有可用同 stem 类别标签的图像 | 126（另外 2 张没有标签，被排除，未让模型猜标签） |
| Top-1 命中 | 111/126 = 88.10% |
| Top-5 命中 | 125/126 = 99.21% |
| 平均最佳真实类别余弦相似度 | 0.2746 |

这是小数据、零样本的 sanity check，不是完整 COCO benchmark。COCO 图经常有多个真实框标签，因此命中定义允许预测匹配任意一个真实类别；这种口径比单标签更宽松。15 个 Top-1 未命中包括了数据集标签/主导类别的歧义，例如 `000000000042.jpg` 真实含 dog 但最高 prompt 是 tennis racket；也有明显的语义相邻误差（dog 图被判为 cat 或 giraffe）。Top-5 命中看起来很高是由该宽松口径及小数据导致的，不应宣称模型通用准确率。

定性例子：查询 `a photo of a dog` 的 Top-5（文件名见终端截图，原图在 `data/images/`）均经目视确认有狗，对应 COCO 标签也都含 dog；前三名分数 0.2781/0.2653/0.2627 是余弦相似度，数值看起来接近而只是相对排序。该例用于展示跨模态检索成功，而上面的 Top-1 检查也保留失败样例。

## 测试与复现

在已下载模型与数据、已建好索引的项目根目录运行：

~~~powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/evaluate.py --out docs/evaluation.json
.venv/Scripts/python.exe -m compileall -q main.py mma scripts tests
.venv/Scripts/python.exe -m pip check
~~~

单元测试覆盖 PDF 文本规范化/切块/标题、主题名解析与打分、SQLite 入库/检索/改名、索引增量与 add_paper/organize_papers 的文件移动（用替身嵌入器，不依赖下载）。评估脚本用真实 E5 与 CLIP 重算，需要 `data/archives/coco128.zip` 的标签；只用论文时加 `--skip-images`。

### 截图说明

[docs/screenshots](docs/screenshots) 的六张图都是本次代码在本机 Windows Terminal 的 PowerShell 窗口中实际运行后，用 Win32 PrintWindow 抓取的**原始窗口截图**。截图保留了标题栏、窗口按钮和终端自动换行；没有重绘、拼接、缩略图或示意图替代。记录脚本先用 `Write-Host` 回显实际要执行的 `.venv\Scripts\python.exe main.py ...` 命令，随后在同一窗口真实执行该命令并显示 stdout；分数、路径、数量、排序均未被改写。图 01–06 依次对应 1600×1120、1500×320、1500×420、1500×1200、1500×520、1500×320 像素。02 只有终端文本行，不带缩略图；可另打开 `data/images/` 里的对应文件查看原图。04 的演示复用了实际的独立索引，所以 `newly indexed: 0` 的原因见上节。可重算的完整数字见 [docs/evaluation.json](docs/evaluation.json)，简洁排版的 [docs/REPORT.pdf](docs/REPORT.pdf) 使用同样六张图。

## 局限

- **主题归档是启发式，不是训练好的分类器。** 词义多义、跨学科论文（视觉/语言/多模态交叉很常见）会误分；全量 dry-run 已有 DETR→NLP、SAM→Generative Models 等明显错误。必须先用 `--dry-run`，真实移动前备份数据。10 篇归档图只是流程演示，不应用来计算准确率。
- **评估的统计效力有限。** 50 篇 PDF、20 条手写查询、126 张带同 stem 标签的图像；标题查询和查询作者都不是独立 held-out。没有置信区间、显著性检验，也不应当成泛化性能或人工金标。
- **图片标签不完美。** 只使用课程 COCO128 zip 的 box 类标签；两张图无对应标签被排除，还可能存在同 stem 缺失/多标签覆盖不全。80 个类 prompt 的评测只说明一致性，不等于通用视觉能力。低分图片相似度不是概率；阈值不可跨查询解读。
- **PDF 只做可抽取文本。** 纯扫描件需要 OCR，本项目未包含 OCR；复杂的公式、表格与双栏版面可能抽乱。图片只被编码为 CLIP 向量，没有图像描述或目标检测。
- **规模。** 每次查询把查询向量和全部 chunk/image 向量做 NumPy 点积，10,576 by 384 的小规模很快，但上百万 chunk 或高并发时应改为 ANN 索引和数据库全文/向量扩展。标题抽取和主题效果也依赖上游模型与文本质量。
- **下载与依赖。** 上游镜像、arXiv 可能限流或改版；本机曾遇到超时/406，需要重试。模型和数据体积大，已从 Git 排除；换个环境要先按上节下载。只在本机 Windows/Python3.12/CPU 验证。重造 PDF 报告的 reportlab 仅是可选排版依赖，不在运行需求里。

## 目录结构

~~~text
main.py                         # 唯一入口：python main.py <command>
mma/
  cli.py                        # argparse 子命令、输出与退出码
  encoders.py                   # E5 / CLIP image / multilingual CLIP text ONNX 封装
  organizer.py                  # index/add/organize 的工作流与文件移动
  pdf_utils.py                  # pypdf 抽取、清洗、标题、分页切块
  store.py                      # SQLite schema、向量读写、Top-k、路径改名
  topics.py                     # 主题名解析、目录名清洗、零样本评分
  config.py, download_utils.py  # 默认路径、manifest、SHA-256 下载/续传
scripts/
  download_models.py            # 按 manifest 下载并校验三个模型
  download_dataset.py           # 50 篇 arXiv PDF + COCO128
  evaluate.py                   # 可复现的标题/改写/图像评估，输出 JSON
  dataset_manifest.json, model_manifest.json
  build_report.py               # 用 ReportLab 生成 docs/REPORT.pdf（可选）
tests/                          # 25 个 unittest
docs/
  REPORT.pdf                    # 作业演示报告
  evaluation.json               # 评估明细与汇总
  screenshots/*.png             # 6 张真实 Windows Terminal 窗口截图（PrintWindow）
requirements.txt                # 应用运行依赖
requirements-report.txt         # 仅重建报告时要的可选依赖（ReportLab）
.gitignore                      # 排除 .venv/ models/ data/ .mma/ .tmp 等大文件
~~~

数据（`data/`）、模型（`models/`）、索引（`.mma/`）和虚拟环境（`.venv/`）都在 `.gitignore` 中，不要把大文件提交到 GitHub。本目录是作业的仓库根目录，上传后即可作为 GitHub 仓库分享。
