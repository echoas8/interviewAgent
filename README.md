# InterviewAgent

一个面向**面试诊断、模拟面试、录音复盘**的 AI Agent 项目。  
支持文字稿诊断、音频诊断、知识库检索、模拟面试、报告导出与会话恢复。

## 功能

- **文字稿诊断**：自动拆分 Q&A，检索知识库，逐题分析并生成报告
- **音频诊断**：支持录音转写、说话人分离、逐题内容分析与语音分析
- **知识库构建**：从 Markdown 面试题库构建 SQLite 知识库并生成向量
- **模拟面试**：从知识库随机抽题，按维度进行面试练习
- **会话管理**：支持历史会话、恢复中断会话、跳题、查看状态
- **报告导出**：支持导出为 Markdown / JSON

## 环境要求

- Python 3.12+
- SQLite
- 对应模型 API Key
- `GITEE_AI_API_KEY`（用于知识库构建与部分音频能力）

## 安装

```bash
uv sync
```

如果你使用 `pip`：

```bash
pip install -e .
```

## 环境变量

按实际使用的模型提供方配置：

- `ANTHROPIC_API_KEY`
- `OPENAI_API_KEY`
- `DEEPSEEK_API_KEY`
- `GITEE_AI_API_KEY`

可选：

- `QUERY_ENGINE_CONFIG_DIR`：自定义 `config/` 目录位置

## 快速开始

启动交互式会话：

```bash
interview-diag start
```

直接诊断文字稿：

```bash
interview-diag diagnose ./input.md
```

诊断音频文件：

```bash
interview-diag diagnose ./input.mpeg -f audio -o ./report.md
```

查看统计：

```bash
interview-diag stats
```

构建知识库：

```bash
interview-diag build-kb -d ../learn-agent-interview
```

## 交互命令

- `/status`：查看当前进度和资源使用
- `/history`：查看历史会话
- `/mock`：开始模拟面试
- `/skip`：跳过当前题目
- `/resume`：恢复上次中断会话
- `/export`：导出报告
- `/help`：查看帮助
- `/exit`：退出

常用别名：

- `/h`、`/sessions`
- `/s`、`/info`
- `/r`、`/continue`
- `/q`、`/quit`
- `/save`、`/download`
- `/?`、`/commands`

## 知识库格式

知识库从 Markdown 导入，推荐结构如下：

```md
## Q1: 你如何设计一个 RAG 系统？

> 来源：xxx

**新手答**
这里写初级回答。

**高手答**
这里写高质量回答。

**差距在哪**
这里写差距分析。
```

支持的维度目录示例：

- `01-architecture-design`
- `02-tool-management`
- `03-fault-tolerance`
- `04-memory-context`
- `05-eval-and-vision`
- `06-multi-agent-collab`
- `07-engineering-pitfalls`
- `08-prompt-engineering`
- `09-rag-retrieval`
- `10-training-and-data`
- `11-ai-code-testing`
- `12-business-ai-engineering`
- `13-project-deep-dive`
- `15-agent-concepts`

每个维度目录下放一个 `index.md` 即可。

## 数据存储

默认会在 `src/data/` 下生成或使用以下数据库：

- `knowledge.db`
- `memory.db`
- `cache.db`
- `sessions.db`
- `audit.db`

## 默认路由

项目使用 `config/routes.yaml` 做模型路由配置，默认会根据任务类型选择对应 provider / model。  
也可以通过命令行参数覆盖模型与提供方。

## 项目结构

- `src/app.py`：应用核心与运行时装配
- `src/main.py`：CLI 入口
- `src/agent/`：Agent 循环、调度、子 Agent
- `src/knowledge/`：知识库导入、存储、检索、Embedding
- `src/audio/`：音频处理、转写、说话人分离
- `src/skills/`：面试技能编排
- `src/tools/`：底层工具实现
- `src/memory/`：记忆与画像
- `src/session/`：会话、检查点与恢复
- `src/permission/`：权限与审计
- `src/hook/`：前后置钩子
- `src/command/`：交互命令系统

## 示例

```bash
# 先构建知识库
interview-diag build-kb -d ../learn-agent-interview

# 启动交互会话
interview-diag start

# 直接诊断文字稿
interview-diag diagnose ./transcript.md -o ./report.md

# 查看统计
interview-diag stats
```
