# 接口约定（D1 草案）
成员 A 提供 src/predict.py，成员 B 的 app.py 只调用此接口，避免各自复制预处理代码。

- load_model(path) -> 已训练模型或明确异常；只加载可信本地模型。
- predict(text, model) -> 字典：
  - label: normal / suspected_fraud
  - score: 浮点分数（取值范围由 score_type 说明）
  - score_type: calibrated_probability / decision_score / uncalibrated_probability
  - model_name: 字符串
  - evidence: 可选、经过脱敏的特征提示列表，不表示因果证据
- text 空白、模型不存在或超长文本时返回友好错误，不伪造结果。
- 特征提示应提示“影响模型判断的文本特征”，不能宣称已证明诈骗。
- UI 不留存用户文本；提示用户通过官方渠道独立核实，不点击陌生链接、不转账或透露验证码。
