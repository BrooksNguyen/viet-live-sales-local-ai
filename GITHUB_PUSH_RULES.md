# GitHub Push Rules & Quality Gates (`viet-live-sales-local-ai`)

Every `git push` to `origin` (`https://github.com/BrooksNguyen/viet-live-sales-local-ai`) is governed by **6 mandatory rules**, mechanically enforced locally via `.githooks/pre-push` (`git config core.hooksPath .githooks`) and remotely via `.github/workflows/ci.yml`.

---

## 1. Conventional Commit & Atomic Step Discipline
- Every commit message **must** follow Conventional Commits:
  `^(feat|fix|data|eval|docs|test|chore|refactor)(\([a-z0-9_-]+\))?: .+`
- Each push must correspond to a verified, self-contained engineering step with zero broken intermediate state.

## 2. Zero Binary / Model Weight Leak Protection
- **Blocked extensions:** `.gguf`, `.onnx`, `.pt`, `.pth`, `.bin`, `.safetensors`, `.npz`, `.wav`, `.mp4`, `.pyc`, `.DS_Store`.
- **Blocked size:** Any tracked file exceeding **5 MB** is rejected before leaving the local machine.
- Model weights stay strictly under `weights/` (git-ignored) and runtime media stays under `tmp_outputs/` or `data/avatar_assets/` (git-ignored).

## 3. Zero Syntax, JSON, or YAML Parse Errors
- Every tracked Python file (`src/`, `evaluation/`, `tests/`) must pass `python -m py_compile`.
- Every `.json` and `.jsonl` file under `data/` and `evaluation/` must parse without error.
- Every `.yaml` file under `configs/` must parse cleanly via `PyYAML`.

## 4. Zero Train / Test Data Leakage
- Whenever `data/processed/viet_live_sales.jsonl` exists alongside `data/processed/test_benchmark*.jsonl`, an automated check verifies **0% normalized comment overlap** between training prompts and benchmark test cases.

## 5. 100% Unit & Integration Test Pass Gate
- `PYTHONPATH=. python -m unittest discover -s tests -v` must execute and exit with code `0` (`0` errors, `0` failures) prior to every push.

## 6. Mandatory `DIARY.md` Update Gate
- Every push to GitHub **must** include an updated entry in `DIARY.md` documenting:
  1. Step ID & timestamp
  2. Scope & engineering objective
  3. Exact files added/modified
  4. Verification commands & measured results

---

## Enabling the Local Pre-Push Hook

Run once after cloning:

```bash
git config core.hooksPath .githooks
chmod +x .githooks/pre-push
```
