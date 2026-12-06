"""Runtime loading and hashing of repository SKILL.md contracts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROLE_SKILLS = {
    "orchestrator": "skills/data-science-orchestrator/SKILL.md",
    "intake_eda": "skills/data-science-intake-eda/SKILL.md",
    "modeling": "skills/data-science-modeling/SKILL.md",
    "validator": "skills/data-science-validator/SKILL.md",
}
HANDOFF_FIELDS = ("inputs", "actions", "artifacts", "evidence", "risks", "checks", "verdict", "next_action")


@dataclass(frozen=True)
class SkillContract:
    role: str
    path: str
    content_sha256: str
    content: str

    def metadata(self) -> dict[str, str]:
        return {"role": self.role, "path": self.path, "content_sha256": self.content_sha256}


class SkillContractRegistry:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.contracts: dict[str, SkillContract] = {}
        for role, relative_path in ROLE_SKILLS.items():
            path = repo_root / relative_path
            if not path.exists():
                raise FileNotFoundError(f"Required runtime skill contract missing for {role}: {path}")
            content_bytes = path.read_bytes()
            self.contracts[role] = SkillContract(role, relative_path, hashlib.sha256(content_bytes).hexdigest(), content_bytes.decode("utf-8"))

    def metadata(self) -> list[dict[str, str]]:
        return [self.contracts[role].metadata() for role in sorted(self.contracts)]

    def handoff(self, role: str, *, inputs: list[str], actions: list[str], artifacts: list[str], evidence: list[str], risks: list[str], checks: list[dict[str, Any]], verdict: str, next_action: str) -> dict[str, Any]:
        if role not in self.contracts:
            raise KeyError(f"No loaded SKILL.md contract for role: {role}")
        if verdict not in {"go", "fix-first", "stop"}:
            raise ValueError(f"Invalid handoff verdict: {verdict}")
        handoff = {"inputs": inputs, "actions": actions, "artifacts": artifacts, "evidence": evidence, "risks": risks, "checks": checks, "verdict": verdict, "next_action": next_action}
        missing = [field for field in HANDOFF_FIELDS if field not in handoff]
        if missing:
            raise AssertionError(f"Incomplete handoff: {missing}")
        handoff["contract"] = self.contracts[role].metadata()
        return handoff
