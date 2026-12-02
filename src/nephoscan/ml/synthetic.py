"""Deterministic synthetic corpus for reproducible demos.

Produces ChangeSample records whose unified diffs contain realistic markers
(dangerous API calls, sanitiser removal, sensitive paths, token entropy) so
the real feature extractor runs unchanged. The dataset ships with the repo
so the full training + evaluation pipeline reproduces in seconds without any
network access or git clones.

The generator is seeded; the same seed always yields the same corpus, and the
output matches the on-disk JSONL format used by `nephoscan risk`.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence

from .dataset import ChangeSample, dump_jsonl


_SENSITIVE_PATHS = (
    "src/auth/session.py",
    "src/auth/login.py",
    "src/crypto/token.py",
    "src/admin/users.py",
    "src/middleware/csrf.py",
    "src/payments/webhook.py",
    "src/oauth/callback.py",
    "src/upload/handler.py",
)
_SAFE_PATHS = (
    "src/ui/colors.py",
    "src/docs/readme.py",
    "src/util/strings.py",
    "src/tests/test_math.py",
    "src/views/layout.py",
    "src/metrics/clock.py",
)

_VULN_SNIPPETS = (
    "    cmd = request.args.get('cmd')",
    "    output = os.system(cmd)",
    "    data = pickle.loads(payload)",
    '    cursor.execute(f"SELECT * FROM users WHERE id = {user_id}")',
    "    hashed = hashlib.md5(password.encode()).hexdigest()",
    "    response = requests.get(url, verify=False)",
    "    return render_template_string(user_html)",
    "    token = request.headers.get('X-Token', 'sk-abcdef1234567890deadbeefcafe')",
    "    return subprocess.check_output(user_input, shell=True)",
    "    html = f'<div>{raw_input}</div>'",
)

_SAFE_SNIPPETS = (
    "    return a + b",
    "    user_id = int(request.args.get('id'))",
    "    cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))",
    "    value = escape(user_input)",
    "    return render_template('page.html', data=sanitize(data))",
    "    hashed = hashlib.sha256(password.encode()).hexdigest()",
    "    response = requests.get(url, timeout=5)",
    "    return int(value) * 2",
    "    logger.debug('checking %s', name)",
    "    return [x for x in items if validate(x)]",
)

_SANITIZERS = (
    "    value = escape(user_input)",
    "    name = html.escape(name)",
    "    body = sanitize(body)",
    "    if not validate(payload): raise ValueError",
)


def _make_diff(path: str, added: Sequence[str], removed: Sequence[str] = ()) -> str:
    """Build a minimal unified diff that parse_unified_diff accepts."""
    old_start = 1
    old_len = max(1, len(removed))
    new_len = max(1, len(added))
    lines = [
        f"diff --git a/{path} b/{path}",
        f"--- a/{path}",
        f"+++ b/{path}",
        f"@@ -{old_start},{old_len} +{old_start},{new_len} @@",
    ]
    for line in removed:
        lines.append(f"-{line}")
    for line in added:
        lines.append(f"+{line}")
    return "\n".join(lines) + "\n"


def _mix(rng: random.Random, pool: Sequence[str], k: int) -> List[str]:
    return [rng.choice(pool) for _ in range(k)]


def generate(n_repos: int = 8, per_repo: int = 60, positive_rate: float = 0.2, seed: int = 0) -> List[ChangeSample]:
    """Build a corpus of ChangeSamples with repo-disjoint structure.

    The corpus is deliberately noisy to reproduce the regime of real
    SZZ-labeled OSV corpora: positives are mostly dangerous, but some look
    benign; negatives are mostly safe, but a fraction touch sensitive paths or
    include one risky call (a refactor that moves unsafe code without adding
    a new vulnerability). Churn correlates with the label but is not
    deterministic, so churn alone beats chance while learned models beat churn.
    """
    rng = random.Random(seed)
    samples: List[ChangeSample] = []
    base_time = 1_650_000_000
    for repo_idx in range(n_repos):
        repo = f"demo-org/repo-{repo_idx:02d}"
        for i in range(per_repo):
            is_positive = rng.random() < positive_rate
            ts = base_time + repo_idx * 86400 * 30 + i * 3600
            if is_positive:
                hard = rng.random() < 0.35
                if hard:
                    path = rng.choice(_SENSITIVE_PATHS[:3] + _SAFE_PATHS)
                    n_add = rng.randint(3, 8)
                    vuln_k = rng.randint(1, 3)
                    added = _mix(rng, _VULN_SNIPPETS, vuln_k) + _mix(rng, _SAFE_SNIPPETS, n_add - vuln_k)
                    removed = _mix(rng, _SANITIZERS, 1) if rng.random() < 0.3 else []
                else:
                    path = rng.choice(_SENSITIVE_PATHS)
                    n_add = rng.randint(6, 18)
                    vuln_k = rng.randint(2, min(n_add, 6))
                    added = _mix(rng, _VULN_SNIPPETS, vuln_k) + _mix(rng, _SAFE_SNIPPETS, n_add - vuln_k)
                    removed = _mix(rng, _SANITIZERS, rng.randint(0, 2))
                rng.shuffle(added)
            else:
                noisy = rng.random() < 0.22
                if noisy:
                    path = rng.choice(_SENSITIVE_PATHS)
                    n_add = rng.randint(5, 12)
                    vuln_k = 1 if rng.random() < 0.5 else 0
                    added = _mix(rng, _VULN_SNIPPETS, vuln_k) + _mix(rng, _SAFE_SNIPPETS, n_add - vuln_k)
                    removed = _mix(rng, _SAFE_SNIPPETS, rng.randint(0, 4))
                else:
                    path = rng.choice(_SAFE_PATHS + _SENSITIVE_PATHS[:2])
                    n_add = rng.randint(2, 10)
                    added = _mix(rng, _SAFE_SNIPPETS, n_add)
                    removed = _mix(rng, _SAFE_SNIPPETS, rng.randint(0, 3))
                rng.shuffle(added)
            diff = _make_diff(path, added, removed)
            samples.append(
                ChangeSample(
                    repo=repo,
                    commit_sha=f"{seed:02x}{repo_idx:02x}{i:04x}".ljust(40, "0"),
                    timestamp=ts,
                    diff=diff,
                    label=1 if is_positive else 0,
                    label_source="synthetic",
                )
            )
    return samples


def write_demo_corpus(out: Path, **kwargs) -> Path:
    """Generate the default demo corpus and write it to `out` as JSONL."""
    samples = generate(**kwargs)
    dump_jsonl(samples, out)
    return out
