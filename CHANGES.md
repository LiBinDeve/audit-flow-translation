# 变更记录

## translation_pipeline.py — 断点续传跳过条件

### 修改前（第87行）
```python
if all(r.translated for r in targets if r.source.strip()):
    continue
```
逻辑：批次内所有有内容的行都有译文，才跳过。只要有 1 个空译文就重跑。

### 修改后（第23–24行新增常量，第88–91行）
```python
RESUME_SKIP_THRESHOLD = 2  # 第23–24行

untranslated = sum(1 for r in targets if r.source.strip() and not r.translated)
if untranslated <= RESUME_SKIP_THRESHOLD:
    continue
```
逻辑：批次内未翻译行数 ≤ 2 时跳过。允许合并留空行（最多容忍 2 行空译文），超过 2 行才视为未完成并重跑。

### 原因
两行日文合并为一行中文时，第二行译文为空字符串 `""`。旧逻辑将空译文等同于未翻译，导致已成功的合并批次在断点续传时被重复处理。
