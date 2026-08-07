"""Integration layer between the web UI and the marivo library.

All marivo calls are wrapped here so the FastAPI routes stay thin and so
failures (load errors, verify errors) are normalized into small view
objects the templates can render without importing marivo themselves.

Targets marivo.semantic 0.4: the catalog exposes typed collections
(``catalog.domains``, ``catalog.entities``, ...) whose ``.items`` are
``CatalogEntry`` objects. Each entry has ``name``/``kind``/``path``/``key``
and a ``details()`` method. Verification runs via ``catalog.verify(ref)``
where ``ref`` is built by the typed ``ms.ref.<kind>(path)`` factory.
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


# Map a web form "kind" (schema.py key) to the catalog collection attribute
# on SemanticCatalog. metric-producing kinds (aggregate/count) both map to
# the metrics collection.
_COLLECTION_ATTR: dict[str, str] = {
    "domain": "domains",
    "entity": "entities",
    "measure_column": "measures",
    "dimension_column": "dimensions",
    "time_dimension_column": "time_dimensions",
    "aggregate": "metrics",
    "count": "metrics",
}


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


def _collection(catalog: object, kind: str) -> object | None:
    attr = _COLLECTION_ATTR.get(kind)
    if attr is None:
        return None
    return getattr(catalog, attr, None)


def list_domains(outcome: LoadOutcome) -> list[str]:
    if outcome.catalog is None:
        return []
    try:
        return sorted(e.name for e in outcome.catalog.domains.items)
    except Exception:  # noqa: BLE001
        return []


def _object_view(entry: object) -> ObjectView:
    # CatalogEntry.details() is a method returning the typed *Details object.
    details = entry
    details_fn = getattr(entry, "details", None)
    if callable(details_fn):
        try:
            details = details_fn()
        except Exception:  # noqa: BLE001 - fall back to the entry itself
            details = entry

    kind_obj = getattr(details, "kind", getattr(entry, "kind", ""))
    # Build a dotted ref id ("entity.sales.orders") from the entry's typed
    # kind + path so it round-trips through _ref_from_id and the URL routes.
    path = getattr(entry, "path", "")
    kind_value = getattr(kind_obj, "value", _kind_str(kind_obj))
    ref_id = f"{kind_value}.{path}" if path else str(getattr(entry, "key", ""))

    location = getattr(details, "source_location", None)
    context = getattr(details, "context", None)
    bd = ""
    if context is not None:
        bd = str(getattr(context, "business_definition", "") or "")
    return ObjectView(
        ref=ref_id,
        kind=_kind_str(kind_obj),
        name=str(getattr(entry, "name", "")),
        domain=getattr(details, "domain", None),
        source_file=str(getattr(location, "file", "")) if location else "",
        source_line=int(getattr(location, "line", 0)) if location else 0,
        business_definition=bd,
    )


def list_objects(outcome: LoadOutcome, kind: str) -> list[ObjectView]:
    if outcome.catalog is None:
        return []
    collection = _collection(outcome.catalog, kind)
    if collection is None:
        return []
    try:
        return [_object_view(e) for e in collection.items]
    except Exception:  # noqa: BLE001
        return []


def _ref_from_id(ref_id: str) -> object | None:
    """Build a typed ref from a dotted id like ``entity.sales.orders``.

    The leading segment is the ref kind (entity/measure/dimension/...); the
    rest is the path passed to ``ms.ref.<kind>(path)``.
    """
    kind, _, path = ref_id.partition(".")
    factory = getattr(ms.ref, kind, None)
    if factory is None or not path:
        return None
    try:
        return factory(path)
    except Exception:  # noqa: BLE001
        return None


def get_object(outcome: LoadOutcome, ref: str) -> ObjectView | None:
    if outcome.catalog is None:
        return None
    ref_obj = _ref_from_id(ref)
    if ref_obj is None:
        return None
    try:
        entry = outcome.catalog.require(ref_obj)
    except Exception:  # noqa: BLE001
        return None
    return _object_view(entry)


def _issue_view(item: object) -> IssueView:
    return IssueView(
        severity=str(getattr(item, "severity", "")),
        kind=str(getattr(item, "kind", "")),
        message=str(getattr(item, "message", "")),
    )


def _verify_view(result: object) -> VerifyView:
    issues = tuple(_issue_view(i) for i in getattr(result, "issues", ()) or ())
    warnings = tuple(_issue_view(w) for w in getattr(result, "warnings", ()) or ())
    ref = getattr(result, "ref", "")
    return VerifyView(
        status=str(getattr(result, "status", "")),
        ref=str(ref) if not isinstance(ref, str) else ref,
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

    ref_obj = _ref_from_id(cg.ref_id)
    if ref_obj is None:
        return AuthorOutcome(
            status="verify_failed",
            ref_id=cg.ref_id,
            file_path=cg.file_path,
            source=cg.source,
            verify=VerifyView(status="failed", ref=cg.ref_id, issues=(), warnings=()),
            errors=[f"Could not build a ref for {cg.ref_id!r}."],
        )

    try:
        result = outcome.catalog.verify(ref_obj)
        verify = _verify_view(result)
    except Exception as exc:  # noqa: BLE001 - keep the file; report verify error
        return AuthorOutcome(
            status="verify_failed",
            ref_id=cg.ref_id,
            file_path=cg.file_path,
            source=cg.source,
            verify=VerifyView(status="failed", ref=cg.ref_id, issues=(), warnings=()),
            errors=[f"catalog.verify raised: {exc}"],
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
