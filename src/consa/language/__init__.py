"""Language: LLM deliberation with cited evidence lines (validity and deletion tests) and a tiny LLM that learns."""
from consa.language.deliberation import (answer_kind, build_prompt, deletion_test, drop_lines, evidence_lines,
                                         grounded, openai_compatible, parse, supports, target_answer,
                                         valid_citation)


def __getattr__(name):
    if name == "TinyLLM":
        from consa.language.tiny_llm import TinyLLM
        return TinyLLM
    raise AttributeError(name)


__all__ = ["build_prompt", "parse", "openai_compatible", "evidence_lines", "supports", "answer_kind",
           "valid_citation", "grounded", "target_answer", "deletion_test", "drop_lines", "TinyLLM"]
