from __future__ import annotations

import abc
import json
import sys
import traceback
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Callable, Iterable

Message = dict[str, str]
LLMCallable = Callable[[list[Message]], str]


@dataclass
class Issue:
    code: str
    message: str
    location: str | None = None
    suggestion: str | None = None
    source: str = "system"
    severity: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    passed: bool
    issues: list[Issue] = field(default_factory=list)
    raw: Any = None

    @classmethod
    def ok(cls) -> "AuditReport":
        return cls(passed=True)

    @classmethod
    def fail(cls, issues: list[Issue], raw: Any = None) -> "AuditReport":
        return cls(passed=False, issues=issues, raw=raw)


@dataclass
class BatchState:
    batch_index: int
    batch_id: str
    round_no: int = 0
    last_output: str = ""
    last_issues: list[Issue] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    max_rounds: int = 3
    verbose: bool = True
    stop_on_batch_failure: bool = False


class AuditedGenerationPipeline(abc.ABC):
    """Generic single-loop pipeline: generate -> hard audit -> model audit -> repair."""

    def __init__(
        self,
        generate_llm: LLMCallable,
        audit_llm: LLMCallable | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.generate_llm = generate_llm
        self.audit_llm = audit_llm or generate_llm
        self.config = config or PipelineConfig()

    def load_source(self) -> None:
        """Load source data into memory before batching."""

    @abc.abstractmethod
    def read_batches(self) -> Iterable[Any]:
        """Yield batch descriptors from in-memory source state."""

    def before_batch(self, batch: Any, state: BatchState) -> None:
        """Optional hook before each batch."""

    def get_generate_system_prompt(self) -> str:
        return ""

    @abc.abstractmethod
    def build_generate_messages(self, batch: Any, state: BatchState) -> list[Message]:
        """Build generation messages for the current batch."""

    def normalize_generated_output(self, raw_output: str) -> str:
        return (raw_output or "").strip()

    def hard_audit(self, batch: Any, output: str, state: BatchState) -> AuditReport:
        return AuditReport.ok()

    def get_audit_system_prompt(self) -> str:
        return ""

    def model_audit_questions(self, batch: Any, output: str, state: BatchState) -> list[str]:
        return []

    def build_repair_messages(
        self,
        batch: Any,
        last_output: str,
        issues: list[Issue],
        state: BatchState,
    ) -> list[Message]:
        payload = {
            "batch": self._to_jsonable(batch),
            "previous_output": last_output,
            "issues": [issue.to_dict() for issue in issues],
            "instruction": "Regenerate the full corrected output. Return only the final output.",
        }
        return [
            {
                "role": "system",
                "content": (
                    "You repair outputs that failed validation. "
                    "Return the full corrected result only."
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
        ]

    @abc.abstractmethod
    def write_result(self, batch: Any, final_output: str, state: BatchState) -> None:
        """Write a passed batch result back into memory."""

    def after_batch(self, batch: Any, final_output: str, state: BatchState, success: bool) -> None:
        """Optional hook after each batch."""

    def on_batch_failed(self, batch: Any, state: BatchState) -> None:
        """Optional hook when a batch exhausts all rounds."""

    def save_output(self) -> None:
        """Persist final in-memory state to local output."""

    def get_batch_id(self, batch: Any, index: int) -> str:
        if isinstance(batch, dict):
            for key in ("batch_id", "id"):
                if key in batch:
                    return str(batch[key])
        return f"batch_{index}"

    def run(self) -> None:
        total = 0
        success_count = 0
        fail_count = 0
        run_error: Exception | None = None

        try:
            self.load_source()

            for index, batch in enumerate(self.read_batches(), start=1):
                total += 1
                state = BatchState(batch_index=index, batch_id=self.get_batch_id(batch, index))

                if self.config.verbose:
                    self._emit(f"\n{'=' * 80}")
                    self._emit(f"Start batch: {state.batch_id}")
                    self._emit(f"{'=' * 80}")

                try:
                    self.before_batch(batch, state)
                    if self._process_one_batch(batch, state):
                        success_count += 1
                    else:
                        fail_count += 1
                except Exception as exc:
                    fail_count += 1
                    self._emit(f"[FATAL] {state.batch_id} crashed: {exc}")
                    traceback.print_exc()
                    if self.config.stop_on_batch_failure:
                        raise
        except Exception as exc:
            run_error = exc
            raise
        finally:
            try:
                self.save_output()
            except Exception as exc:
                self._emit(f"[SAVE OUTPUT ERROR] {exc}")
                traceback.print_exc()
                if run_error is None:
                    raise

        self._emit(f"\nFinished: total={total}, success={success_count}, failed={fail_count}")

    def _process_one_batch(self, batch: Any, state: BatchState) -> bool:
        issues: list[Issue] = []
        last_output = ""
        conversation: list[Message] = []

        for round_no in range(1, self.config.max_rounds + 1):
            state.round_no = round_no
            state.last_issues = issues
            state.metadata.clear()

            if self.config.verbose:
                self._emit(f"\n--- {state.batch_id} | round {round_no}/{self.config.max_rounds} ---")

            if round_no == 1:
                conversation = list(self.build_generate_messages(batch, state))
            else:
                conversation.append({"role": "assistant", "content": last_output})
                repair_messages = self.build_repair_messages(batch, last_output, issues, state)
                conversation.append(repair_messages[-1])
            output = self.normalize_generated_output(self._call_llm(self.generate_llm, conversation))
            state.last_output = output
            last_output = output

            if self.config.verbose:
                preview = output[:240].replace("\n", " ")
                self._emit(f"[GEN] Preview: {preview}")

            hard_report = self.hard_audit(batch, output, state)
            if not hard_report.passed:
                issues = hard_report.issues
                if self.config.verbose:
                    self._emit("[HARD AUDIT] Failed")
                    self._print_issues(issues)
                continue
            if self.config.verbose:
                self._emit("[HARD AUDIT] Passed")

            questions = self.model_audit_questions(batch, output, state)
            if questions:
                model_report = self._run_model_audit(batch, output, questions)
                if not model_report.passed:
                    issues = model_report.issues
                    if self.config.verbose:
                        self._emit("[MODEL AUDIT] Failed")
                        self._print_issues(issues)
                    continue
                if self.config.verbose:
                    self._emit("[MODEL AUDIT] Passed")
            elif self.config.verbose:
                self._emit("[MODEL AUDIT] Skipped")

            self.write_result(batch, output, state)
            self.after_batch(batch, output, state, success=True)
            if self.config.verbose:
                self._emit(f"[DONE] {state.batch_id}")
            return True

        self.on_batch_failed(batch, state)
        self.after_batch(batch, last_output, state, success=False)
        self._emit(f"[FAILED] {state.batch_id} after {self.config.max_rounds} rounds")

        if self.config.stop_on_batch_failure:
            raise RuntimeError(f"{state.batch_id} failed after max_rounds={self.config.max_rounds}")
        return False

    def _run_model_audit(self, batch: Any, output: str, questions: list[str]) -> AuditReport:
        payload = {
            "batch": self._to_jsonable(batch),
            "output": output,
            "questions": questions,
        }
        messages = [
            {"role": "system", "content": self.get_audit_system_prompt()},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
        ]
        raw = self._call_llm(self.audit_llm, messages)
        return self._parse_model_audit_response(raw)

    def _parse_model_audit_response(self, raw: str) -> AuditReport:
        try:
            data = json.loads(self._extract_json_text(raw))
        except Exception as exc:
            return AuditReport.fail(
                [
                    Issue(
                        code="MODEL_AUDIT_PARSE_ERROR",
                        message=f"Failed to parse model audit response: {exc}",
                        suggestion="Return strict JSON.",
                        source="system",
                        severity="high",
                    )
                ],
                raw=raw,
            )

        issues: list[Issue] = []
        for item in data.get("issues", []) or []:
            if not isinstance(item, dict):
                continue
            issues.append(
                Issue(
                    code=str(item.get("code", "MODEL_AUDIT")),
                    message=str(item.get("message", "")).strip(),
                    location=self._none_if_empty(item.get("location")),
                    suggestion=self._none_if_empty(item.get("suggestion")),
                    source="model",
                    severity=str(item.get("severity", "medium")),
                )
            )

        passed = bool(data.get("passed", False))
        if passed and issues:
            passed = False
        if not passed and not issues:
            issues.append(
                Issue(
                    code="MODEL_AUDIT_UNKNOWN",
                    message="Audit model returned passed=false but did not provide issues.",
                    source="model",
                )
            )
        return AuditReport(passed=passed, issues=issues, raw=data)

    def _call_llm(self, llm: LLMCallable, messages: list[Message]) -> str:
        result = llm(messages)
        if result is None:
            return ""
        return result if isinstance(result, str) else str(result)

    def _extract_json_text(self, text: str) -> str:
        text = (text or "").strip()
        if text.startswith("```"):
            parts = text.split("```")
            if len(parts) >= 3:
                text = parts[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()

        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                _, end = decoder.raw_decode(text[index:])
                return text[index : index + end]
            except json.JSONDecodeError:
                continue
        return text

    def _print_issues(self, issues: list[Issue]) -> None:
        for index, issue in enumerate(issues, start=1):
            parts = [
                f"{index}.",
                f"[{issue.source}/{issue.severity}]",
                issue.code,
                issue.message,
            ]
            if issue.location:
                parts.append(f"location={issue.location}")
            if issue.suggestion:
                parts.append(f"suggestion={issue.suggestion}")
            self._emit(" ".join(parts))

    def _emit(self, text: str) -> None:
        stream = sys.stdout
        try:
            print(text)
            return
        except UnicodeEncodeError:
            pass

        encoding = stream.encoding or "utf-8"
        safe_text = text.encode(encoding, errors="backslashreplace").decode(encoding, errors="strict")
        stream.write(safe_text + "\n")
        stream.flush()

    def _to_jsonable(self, value: Any) -> Any:
        if is_dataclass(value):
            return {key: self._to_jsonable(item) for key, item in asdict(value).items()}
        if isinstance(value, dict):
            return {str(key): self._to_jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._to_jsonable(item) for item in value]
        return value

    @staticmethod
    def _none_if_empty(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None
