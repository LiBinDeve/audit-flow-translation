"""Japanese → Chinese game-script translation pipeline."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import openpyxl

from base import (
    AuditedGenerationPipeline,
    AuditReport,
    BatchState,
    Issue,
    Message,
    PipelineConfig,
)
from llm import create_llm
from prompts import AUDIT_SYSTEM_PROMPT, DEFAULT_AUDIT_QUESTIONS, GENERATE_SYSTEM_PROMPT

WINDOW = 10
# 断点续传：批次内未翻译行数 ≤ 此值时跳过（容忍合并留空行）
RESUME_SKIP_THRESHOLD = 7
# 逐行检查：这些符号不应跨行移动
PRESERVED_PER_ROW = ["\\N[", "\\NW[", "￥NW[", "if(s[", "\\CE[", "\\CL", "\\fs[", "\\fn<", "\\c[", "\\{", "\\}", "\\|", "\\.",]
# 批次级检查：对话括号允许因合并而在行间重新分布，只保证批次总数一致
PRESERVED_PER_BATCH = ["「", "」", "『", "』"]


@dataclass
class Row:
    index: int
    source: str
    translated: str = ""


class TranslationPipeline(AuditedGenerationPipeline):

    def __init__(
        self,
        input_path: str | Path,
        output_path: str | Path,
        model: str | None = None,
    ) -> None:
        llm = create_llm(model)
        super().__init__(
            generate_llm=llm,
            config=PipelineConfig(max_rounds=5, verbose=True),
        )
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.progress_path = Path(output_path).with_suffix(".progress.json")
        self.rows: list[Row] = []

    def load_source(self) -> None:
        wb = openpyxl.load_workbook(self.input_path, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        for i, (cell,) in enumerate(ws.iter_rows(min_row=2, min_col=1, max_col=1, values_only=True)):
            self.rows.append(Row(index=i, source=str(cell) if cell is not None else ""))
        wb.close()
        self._load_progress()
        self._emit(f"Loaded {len(self.rows)} rows from {self.input_path.name}")

    def _load_progress(self) -> None:
        """Resume from progress file if it exists."""
        if not self.progress_path.exists():
            return
        saved: dict[str, str] = json.loads(self.progress_path.read_text("utf-8"))
        restored = 0
        for row in self.rows:
            key = str(row.index)
            if key in saved and saved[key]:
                row.translated = saved[key]
                restored += 1
        if restored:
            self._emit(f"Resumed {restored} rows from {self.progress_path.name}")

    def _save_progress(self) -> None:
        """Incrementally persist all translated rows to a JSON file."""
        data = {str(r.index): r.translated for r in self.rows if r.translated}
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_path.write_text(json.dumps(data, ensure_ascii=False), "utf-8")

    def read_batches(self) -> Iterable[dict[str, Any]]:
        for start in range(0, len(self.rows), WINDOW):
            targets = self.rows[start : start + WINDOW]
            # 未翻译行数 ≤ 阈值时跳过（允许合并留空行存在）
            untranslated = sum(1 for r in targets if r.source.strip() and not r.translated)
            if untranslated <= RESUME_SKIP_THRESHOLD:
                continue
            ctx_start = max(0, start - WINDOW)
            yield {
                "batch_id": f"batch_{start // WINDOW + 1}",
                "context": self.rows[ctx_start:start],
                "targets": targets,
            }

    def save_output(self) -> None:
        if not self.rows:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "翻译结果"
        ws.append(["原文", "译文"])
        for r in self.rows:
            ws.append([r.source, r.translated])
        wb.save(str(self.output_path))
        self._emit(f"Saved {len(self.rows)} rows → {self.output_path}")

    def get_generate_system_prompt(self) -> str:
        return GENERATE_SYSTEM_PROMPT

    def build_generate_messages(self, batch: Any, state: BatchState) -> list[Message]:
        context = [{"row": r.index + 1, "src": r.source, "tgt": r.translated} for r in batch["context"]]
        targets = [{"row": r.index + 1, "src": r.source} for r in batch["targets"]]
        user = json.dumps(
            {
                "已翻译参考": context,
                "待翻译": targets,
                "输出要求": f"输出一个JSON数组，恰好{len(targets)}个字符串，"
                "依次对应每行翻译。空行或纯控制符输出空字符串。"
                "只输出JSON数组，无其他内容。/no_think",
            },
            ensure_ascii=False,
        )
        return [
            {"role": "system", "content": self.get_generate_system_prompt()},
            {"role": "user", "content": user},
        ]

    def normalize_generated_output(self, raw: str) -> str:
        text = (raw or "").strip()
        if "<think>" in text:
            _, _, after = text.partition("</think>")
            if after:
                text = after.strip()
        return text

    def build_repair_messages(
        self, batch: Any, last_output: str, issues: list[Issue], state: BatchState,
    ) -> list[Message]:
        targets = [{"row": r.index + 1, "src": r.source} for r in batch["targets"]]
        payload = json.dumps(
            {
                "待翻译": targets,
                "问题列表": [i.to_dict() for i in issues],
                "修复要求": f"根据问题列表修复翻译，输出恰好{len(targets)}个字符串的JSON数组。"
                "只输出JSON数组。/no_think",
            },
            ensure_ascii=False,
        )
        return [{"role": "user", "content": payload}]

    def _parse_translations(self, output: str, expected: int) -> list[str] | AuditReport:
        """Parse model output → list[str]. Accepts both string arrays and object arrays."""
        try:
            data = json.loads(self._extract_json_text(output))
        except Exception as e:
            return AuditReport.fail([
                Issue(code="JSON_PARSE", message=f"输出非有效JSON: {e}",
                      suggestion="只输出JSON字符串数组。")
            ])
        if not isinstance(data, list) or len(data) != expected:
            got = len(data) if isinstance(data, list) else "N/A"
            return AuditReport.fail([
                Issue(code="LEN_MISMATCH", message=f"翻译{got}条 ≠ 原文{expected}条",
                      suggestion=f"输出恰好{expected}个元素。")
            ])
        result: list[str] = []
        for item in data:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                result.append(str(item.get("tgt") or item.get("translated") or ""))
            else:
                result.append(str(item))
        return result

    def hard_audit(self, batch: Any, output: str, state: BatchState) -> AuditReport:
        targets: list[Row] = batch["targets"]
        parsed = self._parse_translations(output, len(targets))
        if isinstance(parsed, AuditReport):
            return parsed

        issues: list[Issue] = []

        # 逐行检查：单行符号，原文几个译文就得几个
        for row, tgt in zip(targets, parsed):
            if not row.source.strip():
                continue
            for token in PRESERVED_PER_ROW:
                sc, tc = row.source.count(token), tgt.count(token)
                if sc != tc:
                    issues.append(Issue(
                        code="SYM", severity="high",
                        message=f"行{row.index+1}: '{token}' 原文{sc} 译文{tc}",
                        location=f"row_{row.index+1}",
                        suggestion=f"保持'{token}'×{sc}",
                    ))

        # 批次级检查：对话括号允许合并时在行间重新分布，只保证总数一致
        for token in PRESERVED_PER_BATCH:
            src_total = sum(r.source.count(token) for r in targets)
            tgt_total = sum(t.count(token) for t in parsed)
            if src_total != tgt_total:
                issues.append(Issue(
                    code="SYM_BATCH", severity="high",
                    message=f"批次'{token}'合计 原文{src_total} 译文{tgt_total}",
                    suggestion=f"批次内'{token}'总数需保持{src_total}个",
                ))

        return AuditReport.fail(issues) if issues else AuditReport.ok()

    def get_audit_system_prompt(self) -> str:
        return AUDIT_SYSTEM_PROMPT

    def model_audit_questions(self, batch: Any, output: str, state: BatchState) -> list[str]:
        return DEFAULT_AUDIT_QUESTIONS

    def write_result(self, batch: Any, final_output: str, state: BatchState) -> None:
        parsed = self._parse_translations(final_output, len(batch["targets"]))
        if isinstance(parsed, list):
            for row, tgt in zip(batch["targets"], parsed):
                self.rows[row.index].translated = tgt
            self._save_progress()
