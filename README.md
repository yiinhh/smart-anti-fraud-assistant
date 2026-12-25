# 智能反诈助手 Smart Anti-Fraud Assistant

人工智能导论两人课程项目。用户可粘贴中文短信/聊天记录，也可以上传截图、PDF、Word、Excel 或文本文件；应用在本机提取文字，调用自行训练的文本分类模型，展示模型估计的诈骗概率，并用内置的官方公开资料解释可疑话术、给出下一步核实步骤。仅作学习与风险提示，不保证认定诈骗或安全。

## 当前状态
数据已清洗，三种基线模型、九组参数实验与冻结后的独立测试评估已完成；默认模型为逻辑回归（测试 F1 91.67%，诈骗标签召回率 94.58%）。前端已重构为统一报表页面，支持图片 OCR、PDF/Word/Excel/文本提取、验证集校准概率、官方资料引用和核实步骤；后端 Python 接口与本地 HTTP API 保留。当前本地测试 28 项通过。模型实验见 [训练报告](docs/MODEL_REPORT.md)，数据清洗见 [数据清洗报告](docs/DATA_CLEANING.md)，官方资料清单见 [官方资料与核实渠道](docs/OFFICIAL_SOURCES.md)。具体任务见 [一周计划](docs/PLAN.md)，数据要求见 [数据方案](data/README.md)，接口约定见 [模型接口](docs/INTERFACE.md)，课程要求逐项对照见 [课程要求对照表](docs/COURSE_REQUIREMENTS.md)，AI 使用记录见 [AI 工具使用说明](docs/AI_USAGE.md)。

## 主要功能
- **双模型检测**：网页可选择逻辑回归（字符级 TF-IDF，快速）或 BERT（上下文语义判断），也可同时运行并对比两种结果；任一模型提示风险时建议进一步核实。分别使用各自验证集阈值，未校准的原始分数不能直接解释为真实诈骗概率，也不进行平均。
- **多格式输入**：文本框；图片（PNG/JPG/WEBP/BMP/TIFF/GIF）本地 OCR；PDF 文字层或无文字层页面的 OCR；Word（含表格与内嵌图片）；Excel；TXT/MD/CSV/TSV/JSON/LOG。
- **长文本分析**：按句/段合并为不超过 600 字符的片段，逐段调用模型；整份文件按最可疑片段给出风险判断，避免长文稀释。
- **概率与理由**：模型工件包含验证集拟合的 sigmoid 校准层，页面展示校准后的诈骗概率和判定阈值；理由来自内置的官方公开资料摘录，并逐个给出链接。
- **核实路径**：先停止操作，再换用独立官方渠道核实；给出客服、公检法、熟人、贷款、链接/App 等不同场景的核实方式，以及 12321、96110、国家反诈中心 App、110 等渠道。
- **本地处理**：文件解析、OCR、模型推理均在本机完成，不调用在线 AI 接口；页面不保存用户输入。
- **官方资料边界**：原因来自固定摘录的官方页面，不实时联网抓取；页面明确标注资料核验日期和“不是事实/法律认定”。

## 最小可交付范围
- 文本或文件输入、模型真实预测、校准后的风险概率、官方资料解释、官方核实路径。
- 字符级 TF-IDF + 朴素贝叶斯、逻辑回归、线性 SVM 三组对比；独立测试集、混淆矩阵、Precision/Recall/F1、误判分析。
- Streamlit 前端连接保存的 sklearn 模型；训练和测试通过独立脚本执行。
- 对风险提示进行人工核验；默认不保存用户输入，不上传真实聊天记录。

## 环境准备（Windows PowerShell）
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
依赖包含本地 OCR 所需的 `rapidocr`、`onnxruntime`，以及 PDF、Word、Excel 解析包。OCR 模型随依赖在本地加载，运行时不调用外部 OCR 服务。工作区验证环境为 Python 3.12.14、scikit-learn 1.10.0；原始模型报告记录的训练环境为 Python 3.11.6、scikit-learn 1.9.1，两者测试指标一致。

在项目根目录使用 venv 中的 Python：
```powershell
.\.venv\Scripts\python.exe scripts/get_data.py --download
.\.venv\Scripts\python.exe scripts/clean_data.py
.\.venv\Scripts\python.exe scripts/train_models.py
.\.venv\Scripts\python.exe -m pytest -q tests
```
前端可通过 src/predict.py 的 Python 接口，或通过 scripts/serve_api.py 启动本地 HTTP API（详见接口约定）。仓库不提交原始或清洗后的文本、可能包含训练词表的模型、虚拟环境、密钥、学生个人信息。原始数据和处理后数据受原数据许可与隐私限制，不重新分发。

## 运行网页

正式模型仅存于授权访问的私有 `smart-anti-fraud-models` 仓库。克隆并运行 `git lfs pull` 后，将该仓库的 `models/` 文件复制到本项目的 `models/` 目录（保持子目录结构）。BERT 运行需要完整的 `models/bert/20261221_080426_full/` 目录，包含模型权重、配置、分词器和验证集阈值文件。

逻辑回归和网页使用主 `.venv`；BERT 自动优先使用独立 `.venv/bert` 环境（否则使用主环境）。若未安装 BERT 依赖，可在 Windows PowerShell 中执行：

```powershell
python -m venv .venv/bert
.\.venv\bert\Scripts\python.exe -m pip install torch==2.9.1 transformers==4.57.1 pandas scikit-learn
```

如已搭建 BERT 训练环境，不需要重装。推理时只加载本地模型，支持 CPU 或可用的 CUDA GPU；长文本分窗口检测，不截掉末尾内容。每次 BERT 分析使用独立进程加载权重，会有额外等待时间。

完成训练并生成 `models/best_model.joblib` 后，在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless=true --server.port=8501 --browser.gatherUsageStats=false
```

浏览器打开后可使用文本样例，或上传 [演示截图](examples/fake_sms_screenshot.png) 测试 OCR。页面中的示例文本与演示图片均为虚构；文件与文本仅在本机解析，输入不会写入项目文件。输入同时提供文字和文件时会合并分析；文件上限 20 MB，文本上限 20,000 字符。界面截图见 [首页](docs/screenshots/app_home.png) 与 [分析报告](docs/screenshots/app_report.png)。

训练脚本会同时生成“模型 + 校准层”工件。若本地模型是在概率校准功能加入之前训练的，请重新运行 `scripts/train_models.py`，否则页面会提示无法显示校准概率。页面在模型缺失、文件解析失败、图片/PDF 未识别出文字时给出明确提示。

## 概率与官方资料
- `src/predict.py` 保留原始模型分数 `score` / `score_type` 的兼容字段；新增的 `probability` 是验证集拟合的校准概率，`probability_threshold` 是原始判定阈值在校准映射下的对应值。测试集不参与校准拟合。
- 模型概率和官方资料是两类互补信号：概率由本地分类模型给出；理由来自 [官方资料与核实渠道](docs/OFFICIAL_SOURCES.md) 中的固定官方页面摘录，不能把二者理解为逐项因果解释。
- 官方页面会更新；链接与原文摘录均记录了 2026-12-21 的核验日期，最终应以发布机构的原始页面为准。

## 协作
主分支 main；成员 A 使用 feature/model，成员 B 使用 feature/app，完成后通过 PR 合并。每日拉取并同步接口。贡献按实际工作记录。

## 最终模型评估（2026-12-23）
已冻结模型与阈值，在原始留出测试集（3,007 条）和复核诊断集（2,960 条）完成五个模型的对比。BERT 原始测试 F1 90.06%、Recall 95.03%，同训练数据的清洗版逻辑回归 F1 88.94%。误报与漏报脱敏案例、评估限制和复现命令见 [最终评估报告](docs/FINAL_EVALUATION.md)。全新独立盲标数据尚未取得。
