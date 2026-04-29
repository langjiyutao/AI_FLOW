---
name: organize-work
description: "Use when the user wants to organize ongoing work in a repo or project: summarize current status, consolidate scattered notes or changes, generate prioritized next actions, prepare handoff notes, or turn recent activity into a clean daily/weekly update."
---

# Organize Work

Use this skill to turn messy project context into a short, decision-ready work summary.

Default outcome:
- one-paragraph status summary
- flat bullets for done, in progress, next, and blockers
- clear separation between observed facts and inferred suggestions

## When To Use

Use this skill when the user asks to:
- 整理工作
- 汇总当前进展
- 生成待办或下一步
- 写交接说明
- 盘点一个仓库最近做了什么
- 把零散文件、笔记、输出结果整理成状态更新

If the user does not specify a format, default to:
- current status
- top priorities
- blockers or risks
- next 3 actions

## Workflow

1. Build context from the workspace first.
Inspect the most relevant sources before writing:
- `git status` and recent commits
- top-level docs such as `README.md`
- changed or recently touched files
- TODO, notes, artifacts, logs, or exported results when present

2. Decide the output shape.
Use the lightest format that fits the request:
- status snapshot: best for “现在进度怎么样”
- action list: best for “接下来做什么”
- handoff: best for “帮我整理给别人接手”
- update memo: best for daily or weekly summary

3. Write for action, not narration.
Prefer short sections with concrete takeaways:
- what changed
- what matters now
- what is blocked
- what should happen next

4. Mark uncertainty explicitly.
Do not invent owners, deadlines, or intentions.
If something is inferred from repo state rather than stated by the user, say so.

## Output Rules

- Keep the main summary short and readable.
- Prefer flat bullets over long prose when listing work items.
- Group by status or priority, not by file inventory.
- Include file links only when they help the reader verify a point quickly.
- If there are no blockers, say so explicitly.
- If there is a likely next step, recommend it clearly.

## Templates

When the user asks for a specific format, read [references/templates.md](references/templates.md) and use the closest template:
- daily update
- weekly update
- handoff note
- cleanup summary
