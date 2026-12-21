# 成员 B 前端接入约定（模型端 v1，2026-12-21 增加概率校准）

成员 A 负责模型、训练、评估与预测接口；成员 B 独立开发前端 app.py。双方不改动对方负责文件，合并时同步接口。算法端不会创建或替换前端页面。

## 运行准备

在仓库根目录，使用 Python 3.11 或相容版本及相同 scikit-learn 版本：
```powershell
python -m pip install -r requirements.txt
python scripts/get_data.py --download
python scripts/clean_data.py
python scripts/train_models.py
```
模型会保存至 models/best_model.joblib（及另外三个模型文件），并包含验证集拟合的概率校准层；模型不存在时不要伪造预测结果，应提示完成训练。模型可能含由训练文本派生的词表，不提交到公开 GitHub，另一位成员从源数据复现；只加载可信本地的 joblib 文件。若本地模型工件早于本次校准更新，需重新运行训练脚本，否则 `probability` 字段为 `None`。

## Python 调用
```python
from src.predict import load_model, predict

model = load_model()  # 默认为 models/best_model.joblib
result = predict(user_text, model)
```
可在 Streamlit 中用 st.cache_resource 缓存 load_model()；只在点击分析按钮后运行 predict。前端不记录、上传、缓存用户输入，不能读取原始数据。

### Streamlit 最小接入示例

```python
import streamlit as st

from src.predict import load_model, predict


@st.cache_resource
def get_model():
    return load_model()  # 默认 models/best_model.joblib


try:
    model = get_model()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.info("请先按 README 完成训练；模型未就绪时不显示预测结果。")
    st.stop()

text = st.text_area("粘贴短信或聊天内容")
if st.button("检测"):
    try:
        result = predict(text, model)
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))  # 直接显示接口返回的中文提示
    else:
        st.write(result["label"])
        st.write(result["probability"], result["probability_threshold"])
        st.caption(result["probability_type"])
        st.info(result["notice"])
```

示例只展示最小接线方式；正式页面还应补充概率校准说明、文件提取状态、官方资料引用和风险边界。原始 `score` 仍保留用于兼容和理解冻结阈值，展示风险概率时优先使用校准后的 `probability`。

| 字段 | 类型 | 语义 |
|---|---|---|
| label | str | normal（模型未检出风险）或 suspected_fraud（模型提示疑似诈骗） |
| score | float | 对疑似诈骗正类的原始模型分数，并不是已预测类别的置信度 |
| score_type | str | uncalibrated_probability（0–1 的未校准概率分数）或 decision_score（可正可负，非概率） |
| threshold | float | 验证集确定的原始分类阈值，score >= threshold 时提示疑似诈骗 |
| probability | float \| None | 验证集 sigmoid 校准后的诈骗类概率；旧工件无校准层时为 None |
| probability_threshold | float \| None | 原始 threshold 经同一校准映射后的概率阈值；`probability >= probability_threshold` 与原始判定一致 |
| probability_type | str \| None | 有校准层时为 calibrated_probability；旧工件为 None |
| model_name | str | 模型标识，如 linear_svm |
| evidence | list[dict] | 匹配输入中的短中文特征、线性贡献和方向；可为空 |
| notice | str | 风险提醒文案，必须展示 |

evidence 元素：feature（中文短片段）、contribution（浮点贡献值）、direction（normal 或 suspected_fraud）。特征影响不是因果、法律判断或完整解释；不要将其展示为指控。对于 `decision_score` 不应直接乘以 100% 或使用百分比进度条；可显示分数和阈值、分数相对阈值的位置。`score_type` 描述原始分数：`uncalibrated_probability` 仍未校准，`decision_score` 不是概率；只有 `probability`（有校准层时）可用于展示风险概率。标签 normal 不是“确定安全”。建议显示“未检测到明显风险，仍需独立核实”。

空白、纯无效字符、超过 2000 字符或清洗后不含模型特征的文本会抛出 ValueError；模型缺失抛出 FileNotFoundError，模型文件格式不合法也会抛出 ValueError。前端捕获并友好显示，禁止用固定结果代替模型输出。样本训练文本一般较短，输入过长要提示分段核验。

## 概率校准（2026-12-21）

- 在模型、验证集阈值和默认模型冻结之后，用验证集原始分数和标签拟合单特征 sigmoid（Platt）校准层；测试集不参与校准。
- 校准层与阈值对应值写入模型工件（`calibrator`、`probability_threshold`），测试指标见 [模型报告](MODEL_REPORT.md)。
- Python/HTTP 接口保留 `score`/`score_type`，新增 `probability`、`probability_threshold`、`probability_type`。标签仍由冻结的原始阈值决定；由于校准为单调映射，`probability >= probability_threshold` 与原始判定一致。
- 界面显示“模型估计的诈骗概率”时使用 `probability`，同时保留判定阈值，不把原始 `score` 直接当概率。若旧工件没有校准层，应提示重新训练而非显示未校准数字作为概率。

## 文件与长文本分析（前端侧，2026-12-21）

文件输入在 Streamlit 前端本地完成，`scripts/serve_api.py` 仍只接受单段文本 JSON 请求：

- `src/file_extract.py`：图片本地 OCR（RapidOCR/ONNX Runtime）；PDF 文字层优先，无文字层页面 OCR；Word 段落、表格与内嵌图片；Excel 单元格；文本文件。解析依赖均在 `requirements.txt`。
- `src/analysis.py`：把提取文本按句/段合并为不超过 600 字符的片段，逐段调用 `predict`；整份文件在任一片段提示疑似时给出疑似标签，概率取最可疑片段；长文本不会用一次 2000 字符截断。
- `src/official_sources.py`：提供确定性的官方公开资料摘录、来源 URL 和关键词规则。风险点理由来自这些页面，非在线搜索生成；页面显式标注核验日期与“非事实/法律认定”。
- 模型概率与官方资料是互补信号，不是逐项因果解释；官方链接只是固定摘录的来源，不能替代读者访问原页面核验。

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
