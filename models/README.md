# 课程项目推理模型

- `best_model.joblib` 为字符级 TF-IDF 与逻辑回归冻结模型，训练环境使用 scikit-learn 1.9.1。工件包含最长 4 字符的特征词表、分类参数及验证阈值。分数未经校准。
- `bert/20261221_080426_full/` 为 Google [bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) 的微调版本。项目修改了分类头与模型权重，用于中文疑似诈骗二分类，并加入验证集阈值。基础模型采用 Apache-2.0，许可文本见 [LICENSE-BERT](LICENSE-BERT)。大权重通过 Git LFS 分发。
- 两个模型均使用来自 [quanshiyun/anti_fraud_dataset](https://huggingface.co/datasets/quanshiyun/anti_fraud_dataset) 的项目清洗版本。上游数据卡标注 GPL-3.0。数据准备、训练与评估见 [项目 README](../README.md) 和 [最终评估](../docs/FINAL_EVALUATION.md)。

请使用可信来源的 joblib 文件。项目用于课程演示和风险提示。
