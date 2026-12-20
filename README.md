# 智能反诈助手 Smart Anti-Fraud Assistant

人工智能导论两人课程项目。目标：用户粘贴中文短信/聊天内容，应用调用自行训练的文本分类模型，展示疑似诈骗风险、参考解释和防范建议。仅作学习与风险提示，不保证认定诈骗或安全。

## 当前状态
数据已清洗，三种基线模型训练与冻结后的测试评估已完成；默认模型为逻辑回归（测试 F1 91.67%，诈骗标签召回率 94.58%），前端由成员 B 开发。模型实验见 [训练报告](docs/MODEL_REPORT.md)。具体任务见 [一周计划](docs/PLAN.md)，数据要求见 [数据方案](data/README.md)，接口约定见 [模型接口](docs/INTERFACE.md)。

## 最小可交付范围
- 文本输入、检测按钮、模型真实预测、风险分数（未校准则不称概率）、辅助提示。
- 字符级 TF-IDF + 朴素贝叶斯、逻辑回归、线性 SVM 三组对比；独立测试集、混淆矩阵、Precision/Recall/F1、误判分析。
- Streamlit 前端连接保存的 sklearn 模型；训练和测试通过独立脚本执行。
- 对风险提示进行人工核验；默认不保存用户输入，不上传真实聊天记录。

## 环境准备（Windows PowerShell）
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
在项目根目录使用 venv 中的 Python：
```powershell
.\.venv\Scripts\python.exe scripts/get_data.py --download
.\.venv\Scripts\python.exe scripts/clean_data.py
.\.venv\Scripts\python.exe scripts/train_models.py
.\.venv\Scripts\python.exe -m pytest -q tests
```
前端可通过 src/predict.py 的 Python 接口，或通过 scripts/serve_api.py 启动本地 HTTP API（详见接口约定）。仓库不提交原始或清洗后的文本、可能包含训练词表的模型、虚拟环境、密钥、学生个人信息。

## 协作
主分支 main；成员 A 使用 feature/model，成员 B 使用 feature/app，完成后通过 PR 合并。每日拉取并同步接口。贡献按实际工作记录。

