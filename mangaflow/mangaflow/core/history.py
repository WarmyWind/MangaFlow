"""Versioned Render History & Rollback Store (inspired by moss-manga-studio).

Archives every panel or whole-page generation and targeted `edit` retouch with full
metadata snapshots (provider, model, seed, prompt, references, edit_instruction, qa_score),
enabling lossless A/B comparison and instant rollback to any prior take.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any


class RenderHistoryStore:
    """Stores immutable versioned snapshots under `<work_dir>/history/<target_id>/`."""

    def __init__(self, work_dir: str | Path) -> None:
        self.root = Path(work_dir) / "history"

    def _target_dir(self, target_id: str) -> Path:
        d = self.root / target_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _index_path(self, target_id: str) -> Path:
        return self._target_dir(target_id) / "versions.json"

    def list_versions(self, target_id: str) -> list[dict[str, Any]]:
        idx_p = self.root / target_id / "versions.json"
        if not idx_p.is_file():
            return []
        return json.loads(idx_p.read_text(encoding="utf-8"))

    def list_all_targets(self) -> list[str]:
        """Return sorted target IDs that currently have archived render history."""
        if not self.root.is_dir():
            return []
        targets: list[str] = []
        for child in sorted(self.root.iterdir()):
            if child.is_dir() and (child / "versions.json").is_file():
                targets.append(child.name)
        return targets

    def summarize_all(self) -> list[dict[str, Any]]:
        """Summarize render history across every target in the project."""
        rows: list[dict[str, Any]] = []
        for tid in self.list_all_targets():
            vers = self.list_versions(tid)
            if not vers:
                continue
            latest = vers[-1]
            rows.append(
                {
                    "target": tid,
                    "versions": len(vers),
                    "latest_version": latest.get("version", len(vers)),
                    "latest_action": latest.get("action", ""),
                    "provider": latest.get("provider", ""),
                    "seed": latest.get("seed", 0),
                    "timestamp": latest.get("timestamp", ""),
                    "edit_instruction": latest.get("edit_instruction", ""),
                }
            )
        return rows

    def record(
        self,
        target_id: str,
        image_path: str | Path,
        *,
        action: str = "generate",  # "generate" | "edit" | "redraw" | "screentone"
        provider: str = "",
        model: str = "",
        seed: int = 0,
        prompt: str = "",
        edit_instruction: str = "",
        references: list[str] | None = None,
        qa_score: float | None = None,
    ) -> dict[str, Any]:
        """Archive a copy of `image_path` as the next version vNNN and return its metadata entry."""
        src = Path(image_path)
        if not src.is_file():
            raise FileNotFoundError(f"Cannot archive missing render file: {src}")
        versions = self.list_versions(target_id)
        next_ver = (versions[-1]["version"] + 1) if versions else 1
        ext = src.suffix or ".png"
        dest = self._target_dir(target_id) / f"v{next_ver:03d}{ext}"
        shutil.copy2(src, dest)

        entry: dict[str, Any] = {
            "version": next_ver,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "action": action,
            "provider": provider,
            "model": model,
            "seed": seed,
            "prompt": prompt,
            "edit_instruction": edit_instruction,
            "references": references or [],
            "qa_score": qa_score,
            "archived_path": str(dest),
        }
        versions.append(entry)
        self._index_path(target_id).write_text(
            json.dumps(versions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return entry

    def restore(self, target_id: str, version: int, active_output_path: str | Path) -> dict[str, Any]:
        """Restore a historical version back onto `active_output_path`."""
        versions = self.list_versions(target_id)
        match = next((v for v in versions if int(v["version"]) == int(version)), None)
        if match is None:
            raise ValueError(f"Version v{version:03d} not found for target '{target_id}'.")
        archived = Path(match["archived_path"])
        if not archived.is_file():
            raise FileNotFoundError(f"Archived image missing: {archived}")
        dest = Path(active_output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archived, dest)
        return match
