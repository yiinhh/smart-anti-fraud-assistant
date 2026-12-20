# 数据计划
目标：中文文本，标签 normal / suspected_fraud；风险标签属于教学数据定义，不代表司法认定。CSV UTF-8 字段：text,label,source,group_id；如有 subtype、synthetic 可追加。
 
## 候选来源（尚未完成下载或人工审查）
0. 优先核查 quanshiyun/anti_fraud_dataset: https://huggingface.co/datasets/quanshiyun/anti_fraud_dataset — 数据卡标注 GPL-3.0，提供中文经济诈骗对话、is_fraud 标签以及现成 train/eval/test 文件。公开预览可见二分类字段；先核查数据的原始来源、构造方式、隐私与 GPL-3.0 分发义务，确认来源合规后再获取。仅抽取 input 文本与 output JSON 中的 is_fraud 标签，禁止将理由、标签或 instruction 混入模型输入。即使使用官方拆分，也检查跨集近重复；如来源无法确认或为合成数据，应相应说明或更换数据。
1. TeleAntiFraud: https://huggingface.co/datasets/JimmyMa99/TeleAntiFraud — 数据卡标注 Apache-2.0；中文电话文本/音频反诈数据，下载需登录并同意共享账户信息。优先核查文本分类数据、许可条款、字段和使用范围；仅处理文本，不下载庞大音频。
2. ChiFraud: https://github.com/xuemingxxx/ChiFraud — 中文网络风险文本研究数据，类别与电诈不同，需另行确认数据许可、任务适配性，未确认前不下载用于训练。
3. Chinese conversation and spam: https://huggingface.co/datasets/paulkm/chinese_conversation_and_spam — 数据卡标注 Apache-2.0；仅作普通/垃圾信息辅助候选，垃圾信息不得直接视为诈骗，需符合授权并重新人工审查标注。
4. UCI SMS Spam Collection: https://doi.org/10.24432/C5CC84 — CC BY 4.0，英文垃圾短信，不适合作为中文反诈系统的主数据；只能用于独立技术验证。

D1 需落实：确认数据下载、许可、来源、标签和隐私。必要时自行编写普通及风险案例的脱敏教育性摘要并由两人交叉标注，标出合成/来源，不把它当真实场景验证。不能复制未授权的聊天记录或可识别个人信息。
 
## 清洗与实验协议
- 去空行、规范 Unicode；脱敏联系方式、个人标识、链接；避免输入文本本身导致隐私曝光。
- 按 label 与 source 统计；根据近重复、来源对话或模板 group_id 分组；先划分训练/验证/测试（目标 70/15/15，若数据集有官方合理划分则优先采用），之后仅在训练数据 fit TF-IDF。
- 三组模型使用相同划分及评价口径；验证集调参/阈值，测试集仅最终评价。
- 原始数据和衍生数据默认不提交 Git；README 记录获取方法、许可和复现步骤。

