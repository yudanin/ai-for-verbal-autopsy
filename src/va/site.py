"""The run viewer site: a static page, plus the run summaries, encrypted with a code or open.

:func:`build_site` writes these files to a folder outside the repository:

* ``index.html``, the viewer (``site_page.html``);
* ``data.enc``, the store summary (:mod:`va.report`) encrypted with AES-256-GCM under a key derived
  from the code with PBKDF2-SHA256; or, in an open build (``open_summary``), ``data.json``, the
  same summary unencrypted, so anyone with the link opens the page. The summary holds aggregates
  only (decision ``viewer-open-summaries``);
* ``.nojekyll``, so GitHub Pages serves the files as they are;
* ``records/<config hash>.enc``, only when the build asked for it: one per prompted-arm run, the
  per-record table of that run's answers (:mod:`va.records`), encrypted the same way, so the page
  downloads only the arm on screen. Public data only.

The page opens ``data.json`` when the site has one; otherwise it asks for the code and decrypts
``data.enc`` in the browser. The record tables always need the code. The encryption runs in Node.js
(``scripts/site_crypto.mjs``), with the same WebCrypto calls the page uses, so no Python package is
needed. The code is passed to Node in an environment variable and is never written anywhere.

The limits are stated in docs/run-viewer.md:

* anyone with the code sees every summary (in an open build, anyone with the link);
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

SITE_FILES = ("index.html", "data.enc", "data.json", ".nojekyll", "records")

#: The folder the per-run record tables go in.
RECORDS_DIR = "records"


class SiteError(RuntimeError):
    """The site cannot be built, encrypted or decrypted as asked."""


def build_site(
    summary: dict[str, Any],
    out: str | Path,
    code: str | None,
    *,
    overwrite: bool = False,
    records: dict[str, Any] | None = None,
    open_summary: bool = False,
) -> Path:
    """Write the viewer and the summary to ``out``: encrypted and checked to decrypt, or, with
    ``open_summary``, unencrypted as ``data.json``. The code is then needed only for the record
    tables, which are always encrypted. The other form of the summary is removed, so a site never
    holds both.

    ``records`` is the per-record tables (:func:`va.records.record_tables`); each run's table is
    written as ``records/<config hash>.enc`` under the same code, wrapped as
    ``{"format", "generated_at", "run"}``. Tables left by an earlier build are removed first, so a
    site never carries a table its summaries do not go with.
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
    if (records or {}).get("runs") and not code:
        raise SiteError("the record tables are encrypted with the code; give one")
    envelope = None
    if not open_summary:
        if not code:
            raise SiteError("the code is empty")
        envelope = encrypt(plaintext, code)
        if decrypt(envelope, code) != plaintext:
            raise SiteError("the encrypted summary does not decrypt back to the summary")
    tables: dict[str, bytes] = {}
    for config_hash, table in ((records or {}).get("runs") or {}).items():
        wrapped = {
            "format": records["format"],
            "generated_at": records.get("generated_at"),
            "run": table,
        }
        text = json.dumps(wrapped, sort_keys=True, ensure_ascii=False).encode("utf-8")
        sealed = encrypt(text, code)
        if decrypt(sealed, code) != text:
            raise SiteError(f"the encrypted records for {config_hash} do not decrypt back")
        tables[config_hash] = sealed
    directory.mkdir(parents=True, exist_ok=True)
    if open_summary:
        (directory / "data.json").write_bytes(plaintext)
        (directory / "data.enc").unlink(missing_ok=True)
    else:
        (directory / "data.enc").write_bytes(envelope)
        (directory / "data.json").unlink(missing_ok=True)
    (directory / "records.enc").unlink(missing_ok=True)  # the single file of earlier builds
    records_dir = directory / RECORDS_DIR
    if records_dir.exists():
        shutil.rmtree(records_dir)
    if tables:
        records_dir.mkdir()
        for config_hash, sealed in tables.items():
            (records_dir / f"{config_hash}.enc").write_bytes(sealed)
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
