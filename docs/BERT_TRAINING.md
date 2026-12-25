# BERT 本地训练指南

本机 RTX 5060 Laptop GPU（约 8 GB 显存）。BERT 与基准模型环境隔离，Python 3.11；所有模型、缓存和日志保存在项目的 Git 忽略目录。不要上传原始数据。

## 安装（只在当前安装进程停止后，且确认依赖未装全时重试）
```powershell
python -m venv .venv/bert
& .\.venv\bert\Scripts\python.exe -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& .\.venv\bert\Scripts\python.exe -m pip install --no-cache-dir 'transformers==4.57.1' 'accelerate>=1.10,<2' 'scikit-learn>=1.4,<2' 'pandas>=2.1,<3'
& .\.venv\bert\Scripts\python.exe -m pip check
```

## 小批量验证
```powershell
& .\.venv\bert\Scripts\python.exe -u scripts/train_bert.py --mode smoke --smoke-train 128 --smoke-eval 64 --batch-size 4 --grad-accum 4 --max-length 256
```
预训练模型使用 google-bert/bert-base-chinese；训练仅从原始训练集分层抽取128条，验证从原始验证集分层抽取64条。验证目的是 GPU、训练更新、评估、保存与重载是否正常，而不是估计最终分类性能。每次训练写入独立运行目录，不覆盖其他模型。

## 正式训练前的要求
将已清洗文件及审核结果放入 data/processed/：
- train_cleaned.csv
- train_review_audit.csv
- train_review_summary.json

主脚本核对原训练集、审计表和清洗后的 group_id、标签变化及所有非标签字段；原始验证集必须匹配 SHA-256，训练集与验证集不得有重合 group_id。发现缺件或不一致应停止并报告。不要以未经清洗的训练集自动替代。

```powershell
& .\.venv\bert\Scripts\python.exe -u scripts/train_bert.py --mode full --max-length 256 --batch-size 4 --grad-accum 4 --epochs 3 --lr 2e-5
```

每轮训练后计算验证集 F1、Precision、Recall、PR-AUC 和混淆矩阵；只在验证集选择分类阈值与最佳 epoch。使用 BF16（可用时），否则 FP16；动态填充，学习率预热和线性衰减。基础模型、传统模型以及原始数据不被覆盖。正式训练不读取测试集；后续需另建独立盲标测试集进行最终评估。

输出：outputs/bert/<运行编号>/run_summary.json 和 models/bert/<运行编号>/。小批量等待日志位于 outputs/bert/smoke_*.log。

当前计划：2026-12-21 08:00（北京时间）单次检查运行。仅在清洗完成、小批量验证通过、电脑在线且 GPU 可用的情况下启动正式训练。
