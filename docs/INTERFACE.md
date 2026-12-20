# 成员 B 前端接入约定（模型端 v1）

成员 A 负责模型、训练、评估与预测接口；成员 B 独立开发前端 app.py。双方不改动对方负责文件，合并时同步接口。算法端不会创建或替换前端页面。

## 运行准备

在仓库根目录，使用 Python 3.11 或相容版本及相同 scikit-learn 版本：
```powershell
python -m pip install -r requirements.txt
python scripts/get_data.py --download
python scripts/clean_data.py
python scripts/train_models.py
```
模型会保存至 models/best_model.joblib（及另外三个模型文件）；模型不存在时不要伪造预测结果，应提示完成训练。模型可能含由训练文本派生的词表，不提交到公开 GitHub，另一位成员从源数据复现；只加载可信本地的 joblib 文件。

## Python 调用
```python
from src.predict import load_model, predict

model = load_model()  # 默认为 models/best_model.joblib
result = predict(user_text, model)
```
可在 Streamlit 中用 st.cache_resource 缓存 load_model()；只在点击分析按钮后运行 predict。前端不记录、上传、缓存用户输入，不能读取原始数据。

| 字段 | 类型 | 语义 |
|---|---|---|
| label | str | normal（模型未检出风险）或 suspected_fraud（模型提示疑似诈骗） |
| score | float | 对疑似诈骗正类的原始模型分数，并不是已预测类别的置信度 |
| score_type | str | uncalibrated_probability（0–1 的未校准概率分数）或 decision_score（可正可负，非概率） |
| threshold | float | 验证集确定的分类阈值，score >= threshold 时提示疑似诈骗 |
| model_name | str | 模型标识，如 linear_svm |
| evidence | list[dict] | 匹配输入中的短中文特征、线性贡献和方向；可为空 |
| notice | str | 风险提醒文案，必须展示 |

evidence 元素：feature（中文短片段）、contribution（浮点贡献值）、direction（normal 或 suspected_fraud）。特征影响不是因果、法律判断或完整解释；不要将其展示为指控。对于 decision_score 不应直接乘以 100% 或使用百分比进度条；可显示分数和阈值、分数相对阈值的位置。概率分数也须注明未校准。标签 normal 不是“确定安全”。建议显示“未检测到明显风险，仍需独立核实”。

空白、纯无效字符、超 2000 字符且缺乏特征的文本会抛出 ValueError；模型缺失抛出 FileNotFoundError。前端捕获并友好显示，禁止用固定结果代替模型输出。样本训练文本一般较短，输入过长要提示分段核验。

## 演示与责任边界
系统仅为课程风险分析工具；通过官方渠道独立核实，不点击陌生链接、不转账或透露验证码。不要保存截图、聊天记录或真实用户身份信息。仅使用脱敏或教学模拟文本演示。

## 可选 HTTP 接口（独立 HTML/JS、React 等前端）

若不使用 Streamlit，运行以下命令启动本地算法服务：
```powershell
python scripts/serve_api.py --port 8765 --allow-origin http://localhost:5173
```
请把 allow-origin 改成前端实际的开发地址（精确匹配，不含路径）。仅绑定 127.0.0.1，不作为公网服务部署；仅允许本地测试使用。

- GET http://127.0.0.1:8765/health：确认模型已加载，返回 status 和 model_name。
- POST http://127.0.0.1:8765/predict：JSON 请求体 {"text":"用户输入文本"}，返回与 Python 接口完全相同的字段。错误返回 400/413/500 以及 {"error":"错误说明"}。
- 前端展示返回 notice；避免把任意 score 都当成概率，不写死分类或预测结果。

```javascript
const response = await fetch("http://127.0.0.1:8765/predict", {
  method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({text: inputText})
});
const result = await response.json();
if (!response.ok) throw new Error(result.error);
```
