"""Verify recorded source identities after source-only refactors.

Runtime checks accept only explicitly verified old/new source hash pairs.
Historical reports can additionally verify the original bytes in local backups.
Neither path rewrites saved manifests or accepts an arbitrary changed source.
"""

import hashlib
import tarfile

from experiments.common import ROOT, digest

# Populated with the verified reranker feature/model relocation identities.
RELOCATED_SOURCES = {
    (
        "work/fit_misty_reranker.py",
        "d10819c330dcc71304a07938b63f6aea4e1b9b998076c03d178082ffeae581e4",
    ): (
        "experiments/fit/misty_reranker.py",
        "a7648f4ec73476f817085a1f0207ad55d3ac760c8c6ddb90a469ba4fc79d810d",
    ),
    (
        "work/misty_reranker_features.py",
        "f0aa80cab796e272d38b809d8895705fc98273e19e3f4ed50e6536971263c9c6",
    ): (
        "bots/misty/features.py",
        "43f2104fdfde4834163cdfaa927f8bd7e4ffc3abbde3a8659d34aacb4575397a",
    ),
    (
        "experiments/fit/misty_reranker.py",
        "ac57bb5db190f7e46a8d9a75956432443d1332fd2727d3661f9d8e3b819db136",
    ): (
        "experiments/fit/misty_reranker.py",
        "a7648f4ec73476f817085a1f0207ad55d3ac760c8c6ddb90a469ba4fc79d810d",
    ),
}


def source_matches(name, expected, *, historical=False):
    path = ROOT / name
    if path.is_file() and digest(path) == expected:
        return True
    target = RELOCATED_SOURCES.get((name, expected))
    if target is not None:
        current, checksum = target
        path = ROOT / current
        if path.is_file() and digest(path) == checksum:
            return True
    if historical:
        # Read matching source bytes only; never extract or execute an archive.
        for archive in sorted(
            (ROOT / "out/refactor-backups").glob("*-before-*.tar.gz")
        ):
            with tarfile.open(archive) as source:
                try:
                    member = source.getmember(name)
                except KeyError:
                    continue
                if member.isfile():
                    with source.extractfile(member) as content:
                        if hashlib.sha256(content.read()).hexdigest() == expected:
                            return True
    return False
