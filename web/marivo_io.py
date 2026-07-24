"""Integration layer between the web UI and the marivo library.

All marivo calls are wrapped here so the FastAPI routes stay thin and so
failures (load errors, verify errors) are normalized into small view
objects the templates can render without importing marivo themselves.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import marivo.semantic as ms
from marivo.config import find_project_root
from marivo.semantic.errors import SemanticLoadFailed

from codegen import CodegenError, CodegenResult, generate
from schema import KINDS, ObjectKind


@dataclass(frozen=True)
class ErrorView:
    kind: str
    message: str
    hint: str
    refs: tuple[str, ...]


@dataclass(frozen=True)
class ObjectView:
    ref: str
    kind: str
    name: str
    domain: str | None
    source_file: str
    source_line: int
    business_definition: str


@dataclass(frozen=True)
class IssueView:
    severity: str
    kind: str
    message: str


@dataclass(frozen=True)
class VerifyView:
    status: str
    ref: str
    issues: tuple[IssueView, ...]
    warnings: tuple[IssueView, ...]


@dataclass(frozen=True)
class LoadOutcome:
    status: str  # "ready" | "errored" | "no_project"
    root: Path | None
    catalog: object | None = None
    errors: tuple[ErrorView, ...] = ()


@dataclass
class AuthorOutcome:
    status: str  # "created" | "verify_failed" | "load_failed" | "error"
    ref_id: str
    file_path: Path
    source: str
    verify: VerifyView | None = None
    load_errors: tuple[ErrorView, ...] = ()
    errors: list[str] = field(default_factory=list)
    rolled_back: bool = False


def resolve_project_root() -> Path | None:
    env_root = os.environ.get("MARIVO_PROJECT_ROOT")
    if env_root:
        path = Path(env_root).resolve()
        return path if (path / "marivo.toml").is_file() else None
    found = find_project_root()
    return found


def _kind_str(kind: object) -> str:
    value = getattr(kind, "value", None)
    if isinstance(value, str):
        return value
    text = str(kind)
    return text.split(".")[-1].lower() if "." in text else text


def _error_view(err: object) -> ErrorView:
    return ErrorView(
        kind=str(getattr(err, "kind", "error")),
        message=str(getattr(err, "message", str(err))),
        hint=str(getattr(err, "hint", "") or ""),
        refs=tuple(getattr(err, "semantic_refs", ()) or ()),
    )


def load_catalog(root: Path) -> LoadOutcome:
    try:
        catalog = ms.load(workspace_dir=root)
    except SemanticLoadFailed as exc:
        return LoadOutcome(status="errored", root=root, errors=tuple(_error_view(e) for e in exc.errors))
    except Exception as exc:  # noqa: BLE001 - surface any load failure to the UI
        return LoadOutcome(
            status="errored",
            root=root,
            errors=(ErrorView(kind="load_error", message=str(exc), hint="", refs=()),),
        )
    return LoadOutcome(status="ready", root=root, catalog=catalog)


def list_domains(outcome: LoadOutcome) -> list[str]:
    if outcome.catalog is None:
        return []
    try:
        objs = outcome.catalog.list("domain").objects
    except Exception:  # noqa: BLE001
        return []
    return sorted(o.name for o in objs)


def _object_view(obj: object) -> ObjectView:
    ref = getattr(obj, "ref", None)
    ref_id = getattr(ref, "id", str(ref))
    location = getattr(obj, "source_location", None)
    context = getattr(obj, "context", None)
    bd = ""
    if context is not None:
        bd = str(getattr(context, "business_definition", "") or "")
    return ObjectView(
        ref=ref_id,
        kind=_kind_str(getattr(obj, "kind", "")),
        name=str(getattr(obj, "name", "")),
        domain=getattr(obj, "domain", None),
        source_file=str(getattr(location, "file", "")) if location else "",
        source_line=int(getattr(location, "line", 0)) if location else 0,
        business_definition=bd,
    )


def list_objects(outcome: LoadOutcome, kind: str) -> list[ObjectView]:
    if outcome.catalog is None:
        return []
    try:
        objs = outcome.catalog.list(kind).objects
    except Exception:  # noqa: BLE001
        return []
    return [_object_view(o) for o in objs]


def get_object(outcome: LoadOutcome, ref: str) -> ObjectView | None:
    if outcome.catalog is None:
        return None
    try:
        obj = outcome.catalog.get(ref)
    except Exception:  # noqa: BLE001
        return None
    return _object_view(obj)


def _verify_view(result: object) -> VerifyView:
    issues = tuple(
        IssueView(
            severity=str(getattr(i, "severity", "")),
            kind=str(getattr(i, "kind", "")),
            message=str(getattr(i, "message", "")),
        )
        for i in getattr(result, "issues", ()) or ()
    )
    warnings = tuple(
        IssueView(
            severity=str(getattr(w, "severity", "")),
            kind=str(getattr(w, "kind", "")),
            message=str(getattr(w, "message", "")),
        )
        for w in getattr(result, "warnings", ()) or ()
    )
    return VerifyView(
        status=str(getattr(result, "status", "")),
        ref=str(getattr(result, "ref", "")),
        issues=issues,
        warnings=warnings,
    )


def _rollback(file_path: Path) -> None:
    try:
        if file_path.is_file():
            file_path.unlink()
    except OSError:
        pass


def write_and_verify(kind: ObjectKind, data: dict[str, str], root: Path) -> AuthorOutcome:
    """Generate, write, load, and verify one object. Rolls back on load failure."""
    try:
        cg: CodegenResult = generate(kind, data, root)
    except CodegenError as exc:
        return AuthorOutcome(
            status="error",
            ref_id="",
            file_path=Path(),
            source="",
            errors=list(exc.errors),
        )

    if cg.file_path.exists():
        return AuthorOutcome(
            status="error",
            ref_id=cg.ref_id,
            file_path=cg.file_path,
            source=cg.source,
            errors=[
                f"File already exists: {cg.file_path}. "
                "Choose another name, or delete the existing file first."
            ],
        )

    cg.file_path.parent.mkdir(parents=True, exist_ok=True)
    if kind.kind == "domain":
        init_file = cg.file_path.parent / "__init__.py"
        if not init_file.exists():
            init_file.write_text("")
    cg.file_path.write_text(cg.source, encoding="utf-8")

    outcome = load_catalog(root)
    if outcome.status != "ready":
        _rollback(cg.file_path)
        return AuthorOutcome(
            status="load_failed",
            ref_id=cg.ref_id,
            file_path=cg.file_path,
            source=cg.source,
            load_errors=outcome.errors,
            rolled_back=True,
        )

    try:
        result = ms.verify_object(ms.ref(cg.ref_id))
        verify = _verify_view(result)
    except Exception as exc:  # noqa: BLE001 - keep the file; report verify error
        return AuthorOutcome(
            status="verify_failed",
            ref_id=cg.ref_id,
            file_path=cg.file_path,
            source=cg.source,
            verify=VerifyView(status="failed", ref=cg.ref_id, issues=(), warnings=()),
            errors=[f"verify_object raised: {exc}"],
        )

    status = "created" if verify.status == "passed" else "verify_failed"
    return AuthorOutcome(
        status=status,
        ref_id=cg.ref_id,
        file_path=cg.file_path,
        source=cg.source,
        verify=verify,
    )


def delete_authored_file(root: Path, domain: str, filename: str) -> bool:
    """Delete one authored model file under models/semantic/<domain>/<filename>.

    Refuses anything that escapes the semantic root or targets _domain.py /
    __init__.py.
    """
    import re

    if not re.fullmatch(r"[a-z][a-z0-9_]*", domain):
        return False
    if not re.fullmatch(r"[a-z_][a-z0-9_]*\.py", filename):
        return False
    if filename in ("_domain.py", "__init__.py", "_exports.py"):
        return False
    semantic_root = (root / "models" / "semantic").resolve()
    target = (semantic_root / domain / filename).resolve()
    try:
        target.relative_to(semantic_root)
    except ValueError:
        return False
    if not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except OSError:
        return False


def get_kind(kind: str) -> ObjectKind | None:
    return KINDS.get(kind)
