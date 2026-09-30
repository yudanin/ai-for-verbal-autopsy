"""The run viewer site: a static page, plus the run summaries encrypted with a code.

:func:`build_site` writes three files to a folder outside the repository:

* ``index.html``, the viewer (``site_page.html``);
* ``data.enc``, the store summary (:mod:`va.report`) encrypted with AES-256-GCM under a key derived
  from the code with PBKDF2-SHA256;
* ``.nojekyll``, so GitHub Pages serves the files as they are;
* ``records.enc``, only when the build asked for it: the per-record table of the prompted arm's
  answers (:mod:`va.records`), encrypted the same way. Public data only.

The page asks for the code and decrypts in the browser. The encryption runs in Node.js
(``scripts/site_crypto.mjs``), with the same WebCrypto calls the page uses, so no Python package is
needed. The code is passed to Node in an environment variable and is never written anywhere.

The limits are stated in docs/run-viewer.md:

* anyone with the code sees every summary;
* someone who downloads ``data.enc`` can try codes offline, so a short code can be guessed;
* changing the code means rebuilding the site.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from va.paths import REPO_ROOT, inside_repository

#: The viewer page copied to ``index.html``.
PAGE = Path(__file__).with_name("site_page.html")

#: The Node.js script that encrypts and decrypts with WebCrypto.
CRYPTO_SCRIPT = REPO_ROOT / "scripts" / "site_crypto.mjs"

SITE_FILES = ("index.html", "data.enc", ".nojekyll", "records.enc")


class SiteError(RuntimeError):
    """The site cannot be built, encrypted or decrypted as asked."""


def build_site(
    summary: dict[str, Any],
    out: str | Path,
    code: str,
    *,
    overwrite: bool = False,
    records: dict[str, Any] | None = None,
) -> Path:
    """Write the viewer and the encrypted summary to ``out``, and check that they decrypt.

    ``records`` is the per-record table (:func:`va.records.record_tables`); it is written as
    ``records.enc`` under the same code. Without it, a ``records.enc`` left by an earlier build is
    removed, so a site never carries a table its summaries do not go with.
    """
    directory = Path(out).resolve()
    if inside_repository(directory):
        raise SiteError(
            f"{directory} is inside the repository. Build the site outside it; it is published "
            "from its own branch (docs/run-viewer.md)."
        )
    existing = [name for name in SITE_FILES if (directory / name).exists()]
    if existing and not overwrite:
        raise SiteError(f"{directory} already holds a site ({existing}); pass overwrite=True")
    plaintext = json.dumps(summary, sort_keys=True, ensure_ascii=False).encode("utf-8")
    envelope = encrypt(plaintext, code)
    if decrypt(envelope, code) != plaintext:
        raise SiteError("the encrypted summary does not decrypt back to the summary")
    table = None
    if records is not None:
        table_text = json.dumps(records, sort_keys=True, ensure_ascii=False).encode("utf-8")
        table = encrypt(table_text, code)
        if decrypt(table, code) != table_text:
            raise SiteError("the encrypted records do not decrypt back to the table")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data.enc").write_bytes(envelope)
    if table is not None:
        (directory / "records.enc").write_bytes(table)
    else:
        (directory / "records.enc").unlink(missing_ok=True)
    shutil.copyfile(PAGE, directory / "index.html")
    (directory / ".nojekyll").write_text("", encoding="utf-8")
    return directory


def encrypt(plaintext: bytes, code: str) -> bytes:
    return _crypto("encrypt", plaintext, code)


def decrypt(envelope: bytes, code: str) -> bytes:
    return _crypto("decrypt", envelope, code)


def _crypto(mode: str, data: bytes, code: str) -> bytes:
    if not code:
        raise SiteError("the code is empty")
    node = shutil.which("node")
    if node is None:
        raise SiteError("Node.js 18 or newer is needed to encrypt the site data")
    result = subprocess.run(
        [node, str(CRYPTO_SCRIPT), mode],
        input=data,
        capture_output=True,
        env={**os.environ, "VA_SITE_CODE": code},
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise SiteError(f"{mode} failed: {message}")
    return result.stdout
