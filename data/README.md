# 中文智能反诈数据集说明

## 数据来源及取得方法

项目当前候选训练数据： [quanshiyun/anti_fraud_dataset](https://huggingface.co/datasets/quanshiyun/anti_fraud_dataset/tree/main)。发布者的数据卡标注 GPL-3.0；尚未独立核实原始对话来源、构造方式及是否含真实个人信息。因此数据仅作课程研究候选，使用前需核对许可、评估隐私，不能声称全部为真实电诈记录。

原始三个文件不进入公开仓库（发现疑似号码和链接）。从源站自行下载至 `data/raw/`，不要将原始文本或数据衍生内容重新分发到公开 GitHub。项目清单 [data-manifest.json](../docs/data-manifest.json) 包含本组本地文件的精确字节数和 SHA-256 校验值。

Windows PowerShell（在仓库根目录运行）：

```powershell
python scripts/get_data.py --download
python scripts/get_data.py
```

第一条命令在明确同意数据来源和使用条件后使用；只下载 manifest 指定的三个文件，校验 SHA-256；已存在同名文件时不覆盖。也可以通过 Hugging Face 页面手动下载到 data/raw/ 后直接运行第二条验证。若哈希不匹配，停止并核对上游版本，不要绕过校验。文件保存在 Git 忽略目录。

## 已核验的本地原始数据（未去重）

| 划分 | 文件 | 原始条数 | 正常 | 诈骗标签 | 无效 | 完全重复额外行 |
|---|---|---:|---:|---:|---:|---:|
| 训练 | train0902_alpaca.jsonl | 24246 | 12120 | 12114 | 12 | 827 |
| 验证 | eval0902_alpaca.jsonl | 3031 | 1528 | 1502 | 1 | 10 |
| 测试 | test0902_alpaca.jsonl | 3031 | 1492 | 1538 | 1 | 14 |
| 合计 | — | 30308 | 15140 | 15154 | 14 | 851 |

注：“无效”指文本为空或标签不是布尔值；全部文件可作为 JSON 数组解析。重复统计仅在有效样本中，文本删除空白后做精确匹配，未检查语义近重复。两份集合之间不同的重复文本数量：训练/验证 183，训练/测试 200，验证/测试 25。不能直接按上游划分训练并声称独立测试，必须去重、检查标签冲突与近重复，保留独立测试集。

补充检查（2026-12-20）：在删除空白后完全相同的有效文本中，发现 **20 组同文不同标签**，既存在于同一划分内，也存在于不同划分之间。清洗时必须明确处理规则（剔除冲突组或人工复核后重新标注）并记录，不能把同一文本的不同标签同时带入训练与评估。

## 格式、字段与标签

虽然文件后缀为 .jsonl，实际是 UTF-8 JSON **数组**，要用 json.load() 解析整个文件，不能逐行 json.loads()。

- input：中文对话文本，唯一模型输入。
- output：JSON 字符串，解析其中的 is_fraud 布尔标签（True=1 疑似诈骗，False=0 正常）。不得将 output 内的其他信息作为模型特征，避免标签泄漏。
- instruction：原任务指令，不用于分类模型输入。

```python
import json
from pathlib import Path

with Path("data/raw/train0902_alpaca.jsonl").open(encoding="utf-8-sig") as f:
    records = json.load(f)
for item in records:
    text = item["input"]
    label = json.loads(item["output"])["is_fraud"]
    if isinstance(text, str) and text.strip() and type(label) is bool:
        y = int(label)
        # 文本脱敏、去重后，才进入训练流程
```

## 后续清洗与评估

1. 过滤无效记录、检查同文不同标签与空值；保留来源和原始划分记录。
2. 脱敏姓名、电话、身份证/账号、邮件、链接等，不能浏览数据记录里的可疑链接，也不对外展示原始话术。
3. 在有效文本标准化后全局去重，近重复按对话/模板分组；重新划分或在不污染测试集的前提下修复原有 split；记录最终数量。TF-IDF 只在训练集拟合，验证集调参，测试集仅用于最终评估。
4. 同样数据划分对比朴素贝叶斯、逻辑回归、线性 SVM；重点报告诈骗类 Precision、Recall、F1、混淆矩阵及典型错误（示例须脱敏）。
5. 额外编制独立的、经人工核验且不泄露隐私的教育案例测试集，清楚标注真实公开摘要/人工构造来源。不可用合成测试声称真实现场效果。

正则初筛已发现 31 条疑似手机号、54 条疑似身份证号码、87 条包含 URL、21 条包含电子邮件的有效文本（类别可能重叠，不能证明这些值真实或有效）。这是暂停公开原始数据的理由；正则筛查不足以替代人工复核。

详细一周计划见 [PLAN.md](../docs/PLAN.md)，模型接口见 [INTERFACE.md](../docs/INTERFACE.md)。

## 已完成的清洗结果

本地处理后的数据已生成：`data/processed/train.csv`、`eval.csv`、`test.csv` 与 `cleaning_report.json`。原始数据 30,308 条，最终 28,827 条，重新检查无精确重复或达到本项目设定的近重复阈值的配对。

复现命令：`python scripts/get_data.py` 验证原始数据后运行 `python scripts/clean_data.py`。处理细节、测试结果、各集合类别数及局限见 [数据清洗与去重报告](../docs/DATA_CLEANING.md)。原始和处理后的文本均不提交 Git。
