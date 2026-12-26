# 智能反诈助手 Smart Anti-Fraud Assistant

人工智能导论两人课程项目。用户可粘贴中文短信/聊天记录，也可以上传截图、PDF、Word、Excel 或文本文件，或者录制/上传一段两个人的对话音频；应用在本机提取文字或转写语音，调用自行训练的文本分类模型，展示模型估计的诈骗概率，并用内置的官方公开资料解释可疑话术、给出下一步核实步骤。仅作学习与风险提示，不保证认定诈骗或安全。

## 当前状态
数据已清洗，三种基线模型、九组参数实验与冻结后的独立测试评估已完成；快速检测模型为逻辑回归（测试 F1 91.67%，诈骗标签召回率 94.58%）。前端已重构为统一报表页面，支持图片 OCR、PDF/Word/Excel/文本提取、验证集校准概率、官方资料引用和核实步骤；新增“语音对话”模式，在本地用 faster-whisper 转写双人对话并给出整段对话风险提示。后端 Python 接口与本地 HTTP API 保留。当前本地测试 37 项通过。模型实验见 [训练报告](docs/MODEL_REPORT.md)，数据清洗见 [数据清洗报告](docs/DATA_CLEANING.md)，官方资料清单见 [官方资料与核实渠道](docs/OFFICIAL_SOURCES.md)。具体任务见 [一周计划](docs/PLAN.md)，数据要求见 [数据方案](data/README.md)，接口约定见 [模型接口](docs/INTERFACE.md)，课程要求逐项对照见 [课程要求对照表](docs/COURSE_REQUIREMENTS.md)，AI 使用记录见 [AI 工具使用说明](docs/AI_USAGE.md)。

## 主要功能
- **双模型检测**：网页可选择逻辑回归（字符级 TF-IDF，快速）或 BERT（上下文语义判断），也可同时运行并对比两种结果；任一模型提示风险时建议进一步核实。分别使用各自验证集阈值，未校准的原始分数不能直接解释为真实诈骗概率，也不进行平均。
- **多格式输入**：文本框；图片（PNG/JPG/WEBP/BMP/TIFF/GIF）本地 OCR；PDF 文字层或无文字层页面的 OCR；Word（含表格与内嵌图片）；Excel；TXT/MD/CSV/TSV/JSON/LOG。
- **双人对话语音**：在“语音对话”模式下用麦克风录制或上传已有音频（最长 10 分钟、20 MB），在本地以 `faster-whisper-small` 转写，按停顿显示时间戳片段，再对整段对话给出风险判断并标注官方话术。系统按转写文本分析，**不会自动区分说话人**；它提示对话中可能存在诈骗引导，不能确认具体哪一方是受害者，也不能据此认定事实。
- **长文本分析**：按句/段合并为不超过 600 字符的片段，逐段调用模型；整份文件按最可疑片段给出风险判断，避免长文稀释。
- **概率与理由**：模型工件包含验证集拟合的 sigmoid 校准层，页面展示校准后的诈骗概率和判定阈值；理由来自内置的官方公开资料摘录，并逐个给出链接。
- **核实路径**：先停止操作，再换用独立官方渠道核实；给出客服、公检法、熟人、贷款、链接/App 等不同场景的核实方式，以及 12321、96110、国家反诈中心 App、110 等渠道。
- **本地处理**：文件解析、OCR、模型推理和语音转写均在本机完成，不调用在线 AI 或在线语音识别接口；页面不保存用户输入。
- **官方资料边界**：原因来自固定摘录的官方页面，不实时联网抓取；页面明确标注资料核验日期和“不是事实/法律认定”。

## 双人对话语音（本地离线）

语音模式是新增扩展功能，用于收听一段两个人的对话，提示其中是否可能存在正在进行的诈骗引导，并给出可回听的时间戳片段；它不是实时监听，也不判断某个人是否已经实际被骗。

- **输入**：浏览器麦克风录音（需要授权），或上传已有音频。支持 WAV/MP3/M4A/AAC/OGG/FLAC/WEBM/OPUS，单个音频不超过 10 分钟、20 MB。右上角“示例录音”中的 **使用示例对话** 可直接加载内置示例并由服务端分析，不需要上传，适合快速演示。
- **处理**：本机用 `faster-whisper-small` 转写，按停顿切分并保留时间戳；把完整转写交给所选逻辑回归/BERT 模型，结合官方话术命中生成统一报告和核实步骤。
- **判断边界**：没有说话人分离或声纹识别，不能确认哪一句是谁说的，也不能确认具体哪一方是受害者。整段对话是否标为“疑似正在被诈骗”由所选模型的阈值决定；如果模型未判定诈骗，但文本命中高风险官方话术，页面会把标题改为“出现高风险话术，需核实”，避免给出过于放心的结论。转写可能受口音、噪声和同音字影响，必须用原始录音核对。
- **隐私与同意**：转写与分析在运行本应用的电脑上完成，不调用在线语音识别或大模型接口，也不会把音频写入项目文件。请只使用本人录音或已获得各方同意的音频。若通过公网隧道访问页面，音频会经隧道服务转发到本机，请勿上传真实敏感对话。
- **模型**：`faster-whisper-small` 来自 [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small)（OpenAI Whisper small 的 CTranslate2 转换版，模型卡标注 MIT），约 464 MB，不随代码仓库分发，首次使用前需运行下载脚本。示例见 [合成双人对话](examples/fake_scam_call.wav) 和 [对话脚本](examples/fake_scam_call.txt)；脚本中的角色标注仅用于演示，系统不会自动识别说话人。

## 最小可交付范围
- 文本或文件输入、模型真实预测、校准后的风险概率、官方资料解释、官方核实路径。
- 字符级 TF-IDF + 朴素贝叶斯、逻辑回归、线性 SVM 三组对比；独立测试集、混淆矩阵、Precision/Recall/F1、误判分析。
- Streamlit 前端连接保存的 sklearn 模型；训练和测试通过独立脚本执行。
- 对风险提示进行人工核验；默认不保存用户输入，不上传真实聊天记录。

## 在另一台电脑独立运行（Windows 教师验收）

安装 **64 位 Python 3.11 或 3.12**，准备代码和已训练模型，即可本地检查。首次安装依赖需要联网，运行时无需下载训练数据或重新训练。快速检测只需要逻辑回归模型，可在 CPU 上运行；使用语音功能还需按下文下载约 464 MB 的本地 ASR 模型。

### 1. 获取代码与模型

只检查逻辑回归时，从 [代码仓库](https://github.com/yiinhh/smart-anti-fraud-assistant) 选择 **Code → Download ZIP** 并完整解压。快速检测所需模型随代码提供。

要体验 BERT 或双模型，请先安装 Git 和 Git LFS，再获取完整权重：

```powershell
git lfs install
git clone https://github.com/yiinhh/smart-anti-fraud-assistant.git
cd smart-anti-fraud-assistant
git lfs pull
```

若已下载 ZIP，也可以从 [BERT 权重文件页](https://github.com/yiinhh/smart-anti-fraud-assistant/blob/main/models/bert/20261221_080426_full/model.safetensors) 下载实际文件并替换同名指针文件。模型文件在项目中的位置如下：

| 检查内容 | 文件在代码项目中的位置 |
|---|---|
| 逻辑回归快速检测 | `models/best_model.joblib` |
| BERT 或双模型对比 | `models/bert/20261221_080426_full/` 整个目录，包括权重、配置、分词器和阈值文件 |
| 双人对话语音 | `models/asr/faster-whisper-small/`（约 464 MB，需用下载脚本获取，仓库不包含） |

确认没有多套一层 `models`。BERT 的 `model.safetensors` 约 409 MB（十进制），若只有几百字节，则是 Git LFS 指针，请重新执行 `git lfs pull` 或向项目组索取完整文件。文本模型只加载项目组提供的可信文件；语音模型按下方脚本从 Hugging Face 的 `Systran/faster-whisper-small` 仓库下载。

### 2. 安装依赖并启动

在解压后的代码目录打开 **PowerShell**，确认当前目录包含 `app.py` 和 `requirements.txt`，再逐条运行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt "scikit-learn==1.9.1"
.\.venv\Scripts\python.exe scripts\download_asr_model.py --model small
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

仅安装 Python 3.12 时，把第一行改为 `py -3.12 -m venv .venv`。如果系统没有 `py`，但 `python --version` 显示 3.11 或 3.12，则可改用 `python -m venv .venv`。命令直接使用虚拟环境中的 Python，无需执行激活脚本。

`download_asr_model.py` 会从默认的 `https://hf-mirror.com` 镜像下载语音模型；如果该镜像不可达，可加 `--endpoint https://huggingface.co` 并确保能访问对应站点。模型下载需要联网，文本检测和已下载模型的运行不需要联网。不体验语音时可以跳过这条命令，页面会提示模型未准备。

### 3. 浏览器验收

1. 打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。页面会自动检测 BERT 权重和运行环境：仅安装基础依赖时默认 **快速检测（逻辑回归）**，配置好 BERT 时默认 **双模型对比**；两种情况下都可以手动切换。
2. 点击 **填入示例**，选择一个示例，再点 **生成分析报告**，检查模型判定、风险分数与提示。可再上传 [演示截图](examples/fake_sms_screenshot.png) 检查 OCR。
3. 切换为 **语音对话**。最省事的是打开右上角 **示例录音**，点击 **使用示例对话**，再点击 **转写并分析示例对话**：示例由运行应用的电脑直接读取并分析，不需要上传。也可以选择 **上传音频**，下载 [示例对话](examples/fake_scam_call.wav) 后上传，或选择 **麦克风录音** 直接录制（需要浏览器授权）。检查整段对话判断、时间戳转写片段和官方话术命中。示例的角色标注只写在 [对话脚本](examples/fake_scam_call.txt) 中，系统不会自动识别说话人；完整功能与限制见上文“双人对话语音”。
4. 当前归档逻辑回归工件未包含概率校准层，运行时可查看原始分数及判定阈值；校准概率仅在加载带校准层的工件时显示。
5. 如启动提示端口已被占用，把启动命令和页面地址中的 `8501` 改成 `8502`。完成后在 PowerShell 中按 **Ctrl+C** 退出。

### 可选：在 CPU 上体验 BERT 和双模型

复制完整 BERT 模型后，在同一代码目录执行以下命令。用 Python 3.12 时相应更改第一行。已安装 BERT 环境的电脑可跳过安装。

```powershell
py -3.11 -m venv .venv\bert
.\.venv\bert\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.\.venv\bert\Scripts\python.exe -m pip install transformers==4.57.1 pandas scikit-learn
```

重新启动网页，选择 BERT 或双模型，再用内置示例生成报告。CPU 首次加载 BERT 可能需要较长时间。BERT 分数为未校准的正类分数。页面启动时若检测不到 BERT 权重或环境，会默认使用快速检测并给出提示；配置好后重启页面即可启用。

## 复现实验（教师体验可跳过）

如需重新训练传统模型，先完成上文依赖安装，再在代码根目录执行：

```powershell
.\.venv\Scripts\python.exe scripts/get_data.py --download
.\.venv\Scripts\python.exe scripts/clean_data.py
.\.venv\Scripts\python.exe scripts/train_models.py
.\.venv\Scripts\python.exe -m pytest -q tests
```

训练脚本生成包含验证集校准层的逻辑回归工件。BERT 训练见 [BERT 训练指南](docs/BERT_TRAINING.md)，冻结模型对比见 [最终评估](docs/FINAL_EVALUATION.md)。Python 与本地 HTTP 调用见 [接口说明](docs/INTERFACE.md)。公开仓库提供代码、实验资料和两套文本推理模型，原始数据及清洗后的训练数据从原始来源单独获取；语音转写模型不在仓库内，需用上文下载脚本获取。模型来源见 [模型说明](models/README.md)。若已下载 ASR 模型，`pytest` 还会运行一次示例语音转写集成测试；未下载时该项自动跳过。

## 概率与官方资料
- `src/predict.py` 保留原始模型分数 `score` / `score_type` 的兼容字段；新增的 `probability` 是验证集拟合的校准概率，`probability_threshold` 是原始判定阈值在校准映射下的对应值。测试集不参与校准拟合。
- 模型概率和官方资料是两类互补信号：概率由本地分类模型给出；理由来自 [官方资料与核实渠道](docs/OFFICIAL_SOURCES.md) 中的固定官方页面摘录，不能把二者理解为逐项因果解释。
- 官方页面会更新；链接与原文摘录均记录了 2026-12-21 的核验日期，最终应以发布机构的原始页面为准。

## 协作
主分支 main；成员 A 使用 feature/model，成员 B 使用 feature/app，完成后通过 PR 合并。每日拉取并同步接口。贡献按实际工作记录。

## 最终模型评估（2026-12-23）
已冻结模型与阈值，在原始留出测试集（3,007 条）和复核诊断集（2,960 条）完成五个模型的对比。BERT 原始测试 F1 90.06%、Recall 95.03%，同训练数据的清洗版逻辑回归 F1 88.94%。误报与漏报脱敏案例、评估限制和复现命令见 [最终评估报告](docs/FINAL_EVALUATION.md)。全新独立盲标数据尚未取得。
