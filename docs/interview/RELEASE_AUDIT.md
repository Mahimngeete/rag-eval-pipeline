# GitHub release audit (private: do not publish)

Date: 2026-12-23. Branch `master`, 5 commits, no remote, no tags. Nothing has been pushed or committed.

## 1. Files

| File or folder | Purpose | Decision | Reason |
|---|---|---|---|
| `backend/app/`, `backend/alembic/` | API, services, migrations | KEEP | Source code |
| `backend/tests/` | Tests with fake models | KEEP | No real keys; the two key-like strings are test values |
| `backend/pyproject.toml`, `uv.lock`, `requirements*.txt` | Dependencies | KEEP | Reproducible install |
| `frontend/src/`, `package.json`, `package-lock.json`, configs | User interface | KEEP | Source code |
| `configs/*.yaml` | Models and defaults | KEEP | No secrets |
| `DEVELOPMENT.md` | Decisions and history | REVIEW MANUALLY | Useful, but it describes an earlier key leak. Harmless once the keys are replaced |
| `README.md`, `LICENSE`, `.env.example`, `.gitignore` | Release files | KEEP | Written or updated now |
| `sample_data/`, `screenshots/` | Demo data and images | KEEP | Fictional content; about 1.7 MB in total |
| `.env` | Your real keys | NEVER UPLOAD | Ignored by Git |
| `data/ragbench.db` | Your documents, chats, results | NEVER UPLOAD | Ignored by Git |
| `data/uploads/` | Two private PDFs | NEVER UPLOAD | A paper by two named authors, and a placement policy |
| `data/chroma/` | Generated vectors | NEVER UPLOAD | Can be rebuilt |
| `data/models/` (240 MB) | Downloaded models | NEVER UPLOAD | Downloads automatically |
| `docs/interview/` | Your private notes | KEEP LOCAL | Excluded on this computer only |
| `docs/benchmark/` | Labels that quote the paper | KEEP LOCAL | Needs the authors' permission |
| `backend/.venv/`, `frontend/node_modules/`, `frontend/dist/`, caches | Generated | NEVER UPLOAD | Ignored by Git |

**Removed from Git tracking: nothing.** No generated or private file was ever tracked.
**Git LFS: not needed.** The largest tracked file is `uv.lock` (360 KB).

## 2. Security

Method: pattern search over every tracked file, every untracked file and **all 460 Git objects**,
including unreachable ones, plus a search for your two current key values.

| Finding | Where | In a commit? | Pushed by `git push`? | Action |
|---|---|---|---|---|
| **Current Groq key** and an older Google key | One leftover object in `.git` (an old `.env.example` that was staged, never committed) | No | No | **Replace the Groq key; revoke the older Google key; then clean up** |
| Current keys | `.env` | No | No | Expected place |
| Two key-like strings | `test_core.py`, `test_hardening.py` | Yes | Yes | None: test values |
| Your email address | Author field of all 5 commits | Yes | **Yes** | Your choice, see section 4 |

- **History rewriting is not needed for secrets.** No commit contains a key.
- The object matters if you copy or zip the whole folder, because `.git` goes with it.
- This corrects an earlier statement of mine, and one in `DEVELOPMENT.md`, that Git held no current key.
- Pattern search can miss unusual secrets. Also turn on GitHub's secret scanning and push protection.

## 3. The old results table

| Strategy | Hit@5 | Multi-page Recall@5 | Faithfulness |
|---|--:|--:|--:|
| Fixed / Semantic / Large | 100 / 100 / 83.3% | 54.5 / 58.9 / 59.9% | 81.5 / 85 / 87.75% |

**Not published.** No output in the repository or database supports it, and faithfulness has never been
measured here. The README uses the results that can be traced.

## 4. Your decisions before publishing

1. **Replace the keys** at Groq and Google.
2. **Clean the leftover object** after that:
   `git reflog expire --expire-unreachable=now --all` and `git gc --prune=now`
3. **Email privacy.** The commits show your email. To hide it, use GitHub's no-reply address. Changing the
   existing five commits means rewriting history, which is safe only before the first push.
4. **Read the README's Author section** and check the repository name and username.
