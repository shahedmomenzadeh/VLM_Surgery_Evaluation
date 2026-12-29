# hf_eval_sync.py
# Opt-in periodic Hugging Face Hub upload & auto-resume for evaluation outputs.

import logging
import os
import shutil
import tempfile
from typing import Iterable, List, Optional

log = logging.getLogger("hf_eval_sync")


def _count_nonempty_lines(path: str) -> int:
    if not path or not os.path.exists(path):
        return 0
    count = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _has_cached_hf_token() -> bool:
    try:
        from huggingface_hub import get_token
        return bool(get_token())
    except Exception:
        return False


class EvalHFSyncer:
    """Uploads evaluation JSONL/summary artifacts to a HF dataset repo periodically and restores on resume."""

    def __init__(
        self,
        repo_id: Optional[str],
        subdir: str = "",
        token: Optional[str] = None,
        private: bool = True,
        upload_interval: int = 25,
        auto_resume: bool = True,
    ):
        self.repo_id = (repo_id or "").strip() or None
        self.subdir = (subdir or "").strip().strip("/")
        self.token = (token or os.environ.get("HF_TOKEN") or "").strip() or None
        self.private = bool(private)
        self.upload_interval = max(1, int(upload_interval or 25))
        self.auto_resume = bool(auto_resume)

        self._counter = 0
        self._next_upload_at = self.upload_interval
        self._repo_ensured = False

    @property
    def enabled(self) -> bool:
        if not self.repo_id:
            return False
        return bool(self.token) or _has_cached_hf_token()

    @classmethod
    def from_args(cls, args) -> "EvalHFSyncer":
        return cls(
            repo_id=getattr(args, "hf_output_repo", None),
            subdir=getattr(args, "hf_output_subdir", "") or "",
            token=getattr(args, "hf_token", None) or os.environ.get("HF_TOKEN"),
            private=bool(getattr(args, "hf_private", True)),
            upload_interval=int(getattr(args, "hf_upload_interval", 25) or 25),
            auto_resume=bool(getattr(args, "hf_auto_resume", True)),
        )

    def _remote_path(self, filename: str) -> str:
        name = os.path.basename(filename)
        return f"{self.subdir}/{name}" if self.subdir else name

    def _get_api(self):
        from huggingface_hub import HfApi
        return HfApi(token=self.token) if self.token else HfApi()

    def _ensure_repo(self, api) -> None:
        if self._repo_ensured or not self.repo_id:
            return
        api.create_repo(
            repo_id=self.repo_id,
            repo_type="dataset",
            private=self.private,
            exist_ok=True,
        )
        self._repo_ensured = True

    def restore_files(self, output_dir: str, filenames: Iterable[str]) -> List[str]:
        """Restores remote JSONL/summary files if local file is missing or shorter (multi-session resume)."""
        if not self.enabled or not self.auto_resume:
            return []

        os.makedirs(output_dir, exist_ok=True)
        restored: List[str] = []
        try:
            from huggingface_hub import hf_hub_download

            api = self._get_api()
            if not api.repo_exists(repo_id=self.repo_id, repo_type="dataset"):
                log.info(f"[hf_eval_sync] Remote dataset repo '{self.repo_id}' does not exist yet — starting fresh.")
                return []

            remote_files = set(api.list_repo_files(repo_id=self.repo_id, repo_type="dataset"))
            for fname in filenames:
                remote_rel = self._remote_path(fname)
                if remote_rel not in remote_files:
                    continue
                local_path = os.path.join(output_dir, os.path.basename(fname))
                with tempfile.TemporaryDirectory() as tmp_dir:
                    dl_path = hf_hub_download(
                        repo_id=self.repo_id,
                        filename=remote_rel,
                        repo_type="dataset",
                        local_dir=tmp_dir,
                        token=self.token,
                        force_download=True,
                    )
                    if local_path.endswith(".jsonl"):
                        local_n = _count_nonempty_lines(local_path)
                        remote_n = _count_nonempty_lines(dl_path)
                        if remote_n > local_n:
                            shutil.copy2(dl_path, local_path)
                            restored.append(local_path)
                            log.info(
                                f"[hf_eval_sync] Restored {remote_rel} -> {local_path} "
                                f"({remote_n} remote lines > {local_n} local lines)."
                            )
                    elif not os.path.exists(local_path):
                        shutil.copy2(dl_path, local_path)
                        restored.append(local_path)
                        log.info(f"[hf_eval_sync] Restored {remote_rel} -> {local_path}.")
        except Exception as exc:
            log.warning(f"[hf_eval_sync] Failed to restore from '{self.repo_id}': {exc}")

        return restored

    def sync_files(self, file_paths: Iterable[str], force: bool = False, step_inc: int = 1) -> bool:
        """Uploads existing files in a single commit every `upload_interval` increments or when `force=True`."""
        if not self.enabled:
            return False

        self._counter += max(0, int(step_inc))
        if not force and self._counter < self._next_upload_at:
            return False

        existing = []
        seen = set()
        for p in file_paths:
            if p and os.path.exists(p) and os.path.getsize(p) > 0:
                norm = os.path.abspath(p)
                if norm not in seen:
                    seen.add(norm)
                    existing.append(p)

        if not existing:
            return False

        try:
            from huggingface_hub import CommitOperationAdd

            api = self._get_api()
            self._ensure_repo(api)
            operations = [
                CommitOperationAdd(
                    path_in_repo=self._remote_path(p),
                    path_or_fileobj=p,
                )
                for p in existing
            ]
            label = "final" if force else f"step {self._counter}"
            api.create_commit(
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=operations,
                commit_message=f"Sync eval outputs ({label}): {', '.join(os.path.basename(p) for p in existing)}",
            )
            while self._next_upload_at <= self._counter:
                self._next_upload_at += self.upload_interval
            log.info(
                f"[hf_eval_sync] Uploaded {len(existing)} file(s) to '{self.repo_id}' ({label})."
            )
            return True
        except Exception as exc:
            log.warning(f"[hf_eval_sync] Upload to '{self.repo_id}' failed ({exc}) — continuing evaluation.")
            return False
