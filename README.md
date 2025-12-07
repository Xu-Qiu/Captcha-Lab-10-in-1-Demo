# Captcha Lab (10-in-1 Demo)

一个集成 10 种验证码题型的前后端示例，同时提供多模态 LLM 联合解题接口（3 个分析 Agent + 1 个执行 Agent）。前端完全本地 Canvas 生成题目，后端暴露 `/api/solve-*` 接口，用于调用 LLM 进行 OCR、坐标/序列规划、逻辑与语义选择等。

项目仓库：https://github.com/Xu-Qiu/Captcha-Lab-10-in-1-Demo

## 功能亮点
- 10 种验证码类型：文字识别、图形选择、滑块、点击定位、口算、3D 文字、逻辑题、拖拽匹配、顺序点击、语义理解。
- 多 Agent 协作：GPT-5.1、Grok-4-fast、Qwen3-vl-flash 三路出题分析，DeepSeek 作为执行校验，支持三轮讨论、私下终票、共识/多数决。
- 纯前端生成：所有题目由 `index.html` 的 Canvas/JS 动态生成，可“换一题”与“Agent 运行”。
- 统一 API：后端为每种题型提供 `/api/solve-xxx-captcha`，返回 `final` 结果与 `transcript`（逐步日志）。
- 可自定义网关：各模型的 Base URL/Key 通过环境变量配置，便于切换自建代理。

## 目录结构
- `agents.py`：Agent 构造与通用工具（消息内容抽取 `message_text` 等）。
- `main.py`：入口。`python main.py captcha` 启动本地 HTTP 服务；`python main.py chat` 命令行与指定 Agent 对话。内置 10 个 solve handler。
- `index.html`：前端演示页面，包含题目生成、用户输入校验、Agent 调用及转录展示。

## 环境要求
- Python 3.10+（建议 3.11/3.12）
- 依赖：`openai` Python SDK

安装依赖：
```bash
pip install openai
```

## 环境变量
| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `GPT51_API_KEY` | GPT-5.1 API Key | 无（缺失会警告，调用时报错） |
| `GPT51_BASE_URL` | GPT-5.1 Base URL | `https://api.qingyuntop.top/v1` |
| `GROK_API_KEY` | Grok API Key | 无 |
| `GROK_BASE_URL` | Grok Base URL | `https://api.qingyuntop.top/v1` |
| `DASHSCOPE_API_KEY` 或 `QWEN_API_KEY` | Qwen API Key | 无 |
| `QWEN_BASE_URL` | Qwen Base URL | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `DEEPSEEK_API_KEY` | DeepSeek 执行 Agent Key | 无 |
| `DEEPSEEK_BASE_URL` | DeepSeek Base URL | `https://api.deepseek.com/v1` |
| `GPT_MODEL` / `GROK_MODEL` / `QWEN_MODEL` / `DEEPSEEK_MODEL` | 覆盖各模型名称 | 代码内默认 |
| `LLM_TIMEOUT` | 每次请求超时（秒） | `18` |
| `LLM_REASON_MAX` | 单次回复最大 tokens | `64` |

> 未设置 Key 时会打印警告；调用对应 Agent 会失败，请按需配置。

## 快速开始：前端 + API 服务
1. 配置所需环境变量（至少一个视觉模型 + DeepSeek 执行 Agent，才可完整多轮协作）。
2. 启动服务（默认 127.0.0.1:8000 并自动打开浏览器）：
   ```bash
   python main.py captcha --host 127.0.0.1 --port 8000 --open
   ```
3. 浏览器中切换题型（顶部下拉/前后按钮），可：
   - 手动作答并点击“验证”；
   - 点击“Agent 运行”触发后端求解，日志会在右侧“log”区域按行滚动显示。

### 仅 CLI 对话
```bash
python main.py chat --agent gpt51 --message "你好" --max-tokens 120
```
`--agent` 取值：`gpt51 | grok | qwen`（或直接填模型名）。

## 后端 API（全部 POST）
每个接口均返回：
```json
{ "final": "<结果或 ERROR>", "transcript": ["过程日志", "..."] }
```

- `/api/solve-text-captcha`  
  请求：`{ "image": "data:image/png;base64,..." }`（纯视觉 OCR）。

- `/api/solve-shape-captcha`  
  请求：`{ "image": "data:image/png;base64,...", "instruction": "选出所有 ..." }`  
  返回的 `final` 为编号字符串（如 `"1 3 7"`）。

- `/api/solve-slider-captcha`  
  请求：`{ "image": "data:image/png;base64,...", "instruction": "..." }`  
  `final` 为带符号百分比（如 `"+3.0"`，右正左负）。

- `/api/solve-click-captcha`  
  请求：`{ "image": "data:image/png;base64,...", "instruction": "..." }`  
  `final` 为 `"x,y"`（像素，原点左下）。

- `/api/solve-math-captcha`  
  请求：`{ "question": "3+5*2=?" }`  
  `final` 为数值字符串。

- `/api/solve-three-captcha`  
  请求：`{ "image": "data:image/png;base64,..." }`（3D 文本）。

- `/api/solve-logic-captcha`  
  请求：`{ "question": "...", "options": ["A", "B", "C"] }`  
  `final` 为选项全文。

- `/api/solve-semantic-captcha`  
  请求：`{ "question": "...", "options": ["苹果", "香蕉"] }`  
  `final` 为选项文本。

- `/api/solve-drag-captcha`  
  请求：`{ "labels": ["词1","词2","词3"] }` 或 `{ "words": [{ "label": "词1" }, ...] }`  
  `final` 形如 `"蓝色->词A;绿色->词B;橙色->词C"`。

- `/api/solve-order-captcha`  
  请求：`{ "image": "data:image/png;base64,..." }`  
  `final` 为顺序坐标 `"x1,y1 x2,y2 ..."`。

> 所有接口均假定请求体 JSON；后端会返回 400/500 提示缺失字段或异常。

## 多 Agent 协作流程概要
1. 三个分析 Agent 获取同一输入（有些含图片 URL，有些纯文本）。  
2. 若初次即一致，则直接交给执行 Agent 验证与裁决；否则进入最多 3 轮公开讨论 + 私下终票。  
3. 若仍无一致，则“少数服从多数”；若无有效票则返回 `ERROR`。  
4. `transcript` 记录每轮提案、讨论与执行器回复，便于前端逐行播放。

## 开发与调试提示
- 仅依赖标准库 + `openai`，无需数据库/缓存。
- 前端直接打开 `index.html` 也可试玩题目，但“Agent 运行”需后端服务支持。
- 默认超时时间较短（18s）；如模型响应较慢，可提升 `LLM_TIMEOUT` 或减少并发调用。
- 如果只想试单模型，可临时注释未配置的 Agent 调用，或确保对应 Key/Base 已设定。

## 示例问题排查
- **Agent 返回空/ERROR**：确认相应模型的 API Key/Base URL；检查网络连通；必要时提高超时。
- **坐标/编号偏差**：前端坐标系统一原点在左下，后端已做解析与排序，但若模型输出格式漂移，可在 `parse_*` 处增加正则兼容。
- **前端图片与请求不一致**：界面刷新后会重绘 Canvas；确保点击“Agent 运行”前未再次刷新或切换题型。

## 许可
本项目采用 MIT License。使用、分发、再发布时请保留原始版权与许可声明，并在显著位置标注来源：

Captcha Lab (10-in-1 Demo) — https://github.com/Xu-Qiu/Captcha-Lab-10-in-1-Demo
