"""Generate marivo semantic model files from form input.

The web UI collects constructor kwargs via forms; this module turns them
into a valid Python source file written under
``<project_root>/models/semantic/<domain>/``. The generated file uses the
same call-form authoring API an agent would write by hand, so the
existing loader and validator verify it with no special-casing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from schema import ObjectKind

_IDENT_RE = re.compile(r"[a-z][a-z0-9_]*$")
_REF_SEGMENT_RE = re.compile(r"[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class CodegenResult:
    """Outcome of generating a model file from form data."""

    source: str
    file_path: Path  # absolute, under models/semantic/<domain>/
    ref_id: str
    domain: str
    object_name: str


class CodegenError(ValueError):
    """Raised when form input cannot be turned into a valid model file."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


def _check_identifier(value: str, label: str, errors: list[str]) -> None:
    if not value:
        errors.append(f"{label} is required.")
    elif not _IDENT_RE.match(value):
        errors.append(
            f"{label} must be a lowercase identifier matching [a-z][a-z0-9_]* (got {value!r})."
        )


def _check_ref(value: str, label: str, expected_prefix: str, min_segments: int, errors: list[str]) -> None:
    if not value:
        errors.append(f"{label} is required.")
        return
    parts = value.split(".")
    if parts[0] != expected_prefix or len(parts) < min_segments:
        errors.append(
            f"{label} must look like '{expected_prefix}.<domain>.<...>' (got {value!r})."
        )
        return
    for seg in parts[1:]:
        if not _REF_SEGMENT_RE.match(seg):
            errors.append(
                f"{label} segment {seg!r} is not a valid identifier."
            )


def _parse_ref_domain_entity(entity_ref: str) -> tuple[str, str]:
    parts = entity_ref.split(".")
    # entity.<domain>.<entity_name>
    return parts[1], parts[2]


def _parse_ref_domain(ref: str) -> str:
    return ref.split(".")[1]


def _ref_path(ref_id: str) -> str:
    """Drop the leading kind prefix from a dotted ref id.

    ``entity.sales.orders`` -> ``sales.orders`` (the path form ms.ref.entity accepts).
    """
    _, _, rest = ref_id.partition(".")
    return rest


def _datasource_name(ref: str) -> str:
    """``datasource.warehouse`` -> ``warehouse`` (or return as-is if no prefix)."""
    _, _, name = ref.partition(".")
    return name or ref


def _ai_context_expr(business_definition: str) -> str:
    bd = business_definition.strip()
    if not bd:
        return ""
    return f"ai_context=ms.ai_context(business_definition={bd!r}),\n    "


def _comma_list(value: str) -> list[str]:
    return [s.strip() for s in value.split(",") if s.strip()]


def derive_domain_and_entity(kind: ObjectKind, data: dict[str, str]) -> tuple[str, str]:
    """Return (domain, entity_name) for entity-scoped kinds, or (name, '') for domain-level."""
    if kind.domain_source == "self":
        return data.get("name", "").strip(), ""
    if kind.domain_source == "domain_field":
        return data.get("domain", "").strip(), data.get("name", "").strip()
    if kind.domain_source == "entity_ref":
        ref = data.get("entity_ref", "").strip()
        domain, entity_name = _parse_ref_domain_entity(ref)
        return domain, entity_name
    if kind.domain_source == "measure_ref":
        ref = data.get("measure_ref", "").strip()
        return _parse_ref_domain(ref), ""
    raise CodegenError([f"unknown domain_source {kind.domain_source!r}"])


def validate(kind: ObjectKind, data: dict[str, str]) -> list[str]:
    """Return a list of validation error messages (empty if valid)."""
    errors: list[str] = []
    for field in kind.fields:
        raw = data.get(field.name, "")
        value = raw.strip() if field.input != "checkbox" else raw
        if field.required and not value:
            errors.append(f"{field.label} is required.")
    # Identifier checks
    if kind.kind == "domain":
        _check_identifier(data.get("name", "").strip(), "Domain name", errors)
        if not data.get("owner", "").strip():
            errors.append("Owner is required.")
    elif kind.kind == "entity":
        _check_identifier(data.get("name", "").strip(), "Entity name", errors)
        domain = data.get("domain", "").strip()
        if not _IDENT_RE.match(domain):
            errors.append("Domain must be an existing lowercase identifier.")
        _check_ref(data.get("datasource_ref", "").strip(), "Datasource ref", "datasource", 2, errors)
        source_kind = data.get("source_kind", "table").strip()
        if source_kind not in ("table", "parquet", "csv", "json"):
            errors.append(f"Unknown source kind {source_kind!r}.")
        if not data.get("source_arg", "").strip():
            errors.append("Source argument is required.")
    elif kind.kind in ("measure_column", "dimension_column", "time_dimension_column", "count"):
        _check_ref(data.get("entity_ref", "").strip(), "Entity ref", "entity", 3, errors)
        _check_identifier(data.get("name", "").strip(), "Name", errors)
    elif kind.kind == "aggregate":
        _check_ref(data.get("measure_ref", "").strip(), "Measure ref", "measure", 4, errors)
        _check_identifier(data.get("name", "").strip(), "Name", errors)
    return errors


def build_ref_id(kind: ObjectKind, domain: str, entity_name: str, name: str) -> str:
    return kind.ref_template.format(domain=domain, entity_name=entity_name, name=name)


def build_filename(kind: ObjectKind, entity_name: str, name: str) -> str:
    return kind.filename_template.format(entity_name=entity_name, name=name)


def render_source(kind: ObjectKind, data: dict[str, str]) -> str:
    """Render the Python source for one model file from validated form data."""
    business_definition = data.get("business_definition", "").strip()
    ai = _ai_context_expr(business_definition)

    if kind.kind == "domain":
        name = data["name"].strip()
        owner = data["owner"].strip()
        return (
            f'"""Authored via marivo-web: domain {name}."""\n'
            f"import marivo.semantic as ms\n"
            f"\n"
            f"ms.domain(\n"
            f"    name={name!r},\n"
            f"    owner={owner!r},\n"
            f"    {ai}"
            f")\n"
        )

    if kind.kind == "entity":
        name = data["name"].strip()
        domain = data["domain"].strip()
        datasource_name = _datasource_name(data["datasource_ref"].strip())
        source_kind = data["source_kind"].strip()
        source_arg = data["source_arg"].strip()
        pk = _comma_list(data.get("primary_key", ""))
        pk_repr = ", ".join(repr(p) for p in pk)
        pk_line = f"primary_key=[{pk_repr}],\n    " if pk else ""
        return (
            f'"""Authored via marivo-web: entity {domain}.{name}."""\n'
            f"import marivo.datasource as md\n"
            f"import marivo.semantic as ms\n"
            f"\n"
            f"{name} = ms.entity(\n"
            f"    name={name!r},\n"
            f"    datasource=ms.ref.datasource({datasource_name!r}),\n"
            f"    source=md.{source_kind}({source_arg!r}),\n"
            f"    {pk_line}domain=ms.ref.domain({domain!r}),\n"
            f"    {ai}"
            f")\n"
        )

    if kind.kind == "measure_column":
        name = data["name"].strip()
        entity_path = _ref_path(data["entity_ref"].strip())
        column = data["column"].strip()
        additivity = data["additivity"].strip()
        unit = data.get("unit", "").strip()
        unit_line = f"unit={unit!r},\n    " if unit else ""
        return (
            f'"""Authored via marivo-web: measure {entity_path}.{name}."""\n'
            f"import marivo.semantic as ms\n"
            f"\n"
            f"{name} = ms.measure_column(\n"
            f"    name={name!r},\n"
            f"    entity=ms.ref.entity({entity_path!r}),\n"
            f"    column={column!r},\n"
            f"    additivity={additivity!r},\n"
            f"    {unit_line}{ai}"
            f")\n"
        )

    if kind.kind == "dimension_column":
        name = data["name"].strip()
        entity_path = _ref_path(data["entity_ref"].strip())
        column = data["column"].strip()
        return (
            f'"""Authored via marivo-web: dimension {entity_path}.{name}."""\n'
            f"import marivo.semantic as ms\n"
            f"\n"
            f"{name} = ms.dimension_column(\n"
            f"    name={name!r},\n"
            f"    entity=ms.ref.entity({entity_path!r}),\n"
            f"    column={column!r},\n"
            f"    {ai}"
            f")\n"
        )

    if kind.kind == "time_dimension_column":
        name = data["name"].strip()
        entity_path = _ref_path(data["entity_ref"].strip())
        column = data["column"].strip()
        granularity = data["granularity"].strip()
        is_default = data.get("is_default") in ("on", "true", "True", "1")
        default_line = f"is_default={is_default!r},\n    " if is_default else ""
        return (
            f'"""Authored via marivo-web: time dimension {entity_path}.{name}."""\n'
            f"import marivo.semantic as ms\n"
            f"\n"
            f"{name} = ms.time_dimension_column(\n"
            f"    name={name!r},\n"
            f"    entity=ms.ref.entity({entity_path!r}),\n"
            f"    column={column!r},\n"
            f"    granularity={granularity!r},\n"
            f"    {default_line}{ai}"
            f")\n"
        )

    if kind.kind == "aggregate":
        name = data["name"].strip()
        measure_path = _ref_path(data["measure_ref"].strip())
        agg = data["agg"].strip()
        unit = data.get("unit", "").strip()
        unit_line = f"unit={unit!r},\n    " if unit else ""
        return (
            f'"""Authored via marivo-web: metric {measure_path.rsplit(".", 1)[0]}.{name}."""\n'
            f"import marivo.semantic as ms\n"
            f"\n"
            f"{name} = ms.aggregate(\n"
            f"    name={name!r},\n"
            f"    measure=ms.ref.measure({measure_path!r}),\n"
            f"    agg={agg!r},\n"
            f"    {unit_line}{ai}"
            f")\n"
        )

    if kind.kind == "count":
        name = data["name"].strip()
        entity_path = _ref_path(data["entity_ref"].strip())
        return (
            f'"""Authored via marivo-web: metric {entity_path}.{name}."""\n'
            f"import marivo.semantic as ms\n"
            f"\n"
            f"{name} = ms.count(\n"
            f"    name={name!r},\n"
            f"    entity=ms.ref.entity({entity_path!r}),\n"
            f"    {ai}"
            f")\n"
        )

    raise CodegenError([f"codegen not implemented for kind {kind.kind!r}"])


def generate(kind: ObjectKind, data: dict[str, str], project_root: Path) -> CodegenResult:
    """Validate, derive identity, and render source for one object."""
    errors = validate(kind, data)
    if errors:
        raise CodegenError(errors)

    domain, entity_name = derive_domain_and_entity(kind, data)
    name = data["name"].strip() if kind.kind != "domain" else domain
    ref_id = build_ref_id(kind, domain, entity_name, name)
    filename = build_filename(kind, entity_name, name)

    domain_dir = project_root / "models" / "semantic" / domain
    file_path = (domain_dir / filename).resolve()
    # Path safety: must stay under models/semantic/
    semantic_root = (project_root / "models" / "semantic").resolve()
    try:
        file_path.relative_to(semantic_root)
    except ValueError as exc:
        raise CodegenError([f"resolved file path escapes models/semantic/: {file_path}"]) from exc

    source = render_source(kind, data)
    return CodegenResult(
        source=source,
        file_path=file_path,
        ref_id=ref_id,
        domain=domain,
        object_name=name,
    )
