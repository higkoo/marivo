"""Form schema for the marivo-web authoring UI.

Each ``ObjectKind`` mirrors the call-form authoring contract of
``marivo.semantic`` 0.4 (the kwargs the matching ``ms.<kind>(...)``
constructor accepts) so the web form collects exactly what codegen.py
needs to emit a valid model file. Only call-form objects (those that do
not require a Python expression body) are supported in this first slice;
decorator-form objects (``@ms.dimension``, ``@ms.measure``,
``@ms.metric``) are out of scope because they need an expression body a
form cannot produce safely.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

GRANULARITIES = (
    "year",
    "quarter",
    "month",
    "week",
    "day",
    "hour",
    "minute",
    "second",
)

AGGREGATIONS = (
    "sum",
    "count",
    "count_distinct",
    "min",
    "max",
    "mean",
    "median",
)

ADDITIVITIES = ("additive", "non_additive")

SOURCE_KINDS = ("table", "parquet", "csv", "json")

_IDENT_RE = r"[a-z][a-z0-9_]*"


@dataclass(frozen=True)
class Field:
    """A single form field definition."""

    name: str
    label: str
    input: str  # text | textarea | select | checkbox
    required: bool
    options: tuple[str, ...] = ()
    placeholder: str = ""
    help: str = ""
    default: str = ""

    @property
    def is_select(self) -> bool:
        return self.input == "select"


@dataclass(frozen=True)
class ObjectKind:
    """Authoring contract for one object kind, mirrored from ms.help."""

    kind: str
    label: str
    description: str
    fields: tuple[Field, ...]
    # ref id template, e.g. "measure.{domain}.{entity_name}.{name}"
    ref_template: str
    # where the owning domain comes from:
    #   "self"         -> the object's own name (domain object)
    #   "domain_field" -> read from the domain field (entity)
    #   "entity_ref"   -> parsed from the entity_ref field
    #   "measure_ref"  -> parsed from the measure_ref field
    domain_source: str
    # filename template relative to models/semantic/<domain>/
    # uses {name} and {entity_name}
    filename_template: str


_BUSINESS_DEFINITION = Field(
    name="business_definition",
    label="Business definition",
    input="textarea",
    required=False,
    placeholder="Plain-language meaning for this object, shown to agents and analysts.",
    help="Stored as ai_context(business_definition=...). Optional but recommended.",
)


def _ai_context_field() -> Field:
    return _BUSINESS_DEFINITION


KINDS: Mapping[str, ObjectKind] = {
    "domain": ObjectKind(
        kind="domain",
        label="Domain",
        description="Declare a semantic domain namespace (creates models/semantic/<name>/_domain.py).",
        fields=(
            Field(
                name="name",
                label="Domain name",
                input="text",
                required=True,
                placeholder="sales",
                help="Lowercase identifier, must be unique in the project.",
            ),
            Field(
                name="owner",
                label="Owner",
                input="text",
                required=True,
                placeholder="Mina Zhang",
                help="Human accountable for this domain's semantic correctness.",
            ),
            _ai_context_field(),
        ),
        ref_template="domain.{name}",
        domain_source="self",
        filename_template="_domain.py",
    ),
    "entity": ObjectKind(
        kind="entity",
        label="Entity",
        description="Declare an entity over one structured physical source.",
        fields=(
            Field(
                name="domain",
                label="Domain",
                input="select",
                required=True,
                options=(),  # populated dynamically at render time
                help="Existing domain to place this entity under.",
            ),
            Field(
                name="name",
                label="Entity name",
                input="text",
                required=True,
                placeholder="orders",
            ),
            Field(
                name="datasource_ref",
                label="Datasource ref",
                input="text",
                required=True,
                placeholder="datasource.warehouse",
                help="Datasource name; emitted as ms.ref.datasource(name).",
            ),
            Field(
                name="source_kind",
                label="Source kind",
                input="select",
                required=True,
                options=SOURCE_KINDS,
                default="table",
            ),
            Field(
                name="source_arg",
                label="Source argument",
                input="text",
                required=True,
                placeholder="orders  (table name or file path)",
                help="Table name for md.table(...), or a path for parquet/csv/json.",
            ),
            Field(
                name="primary_key",
                label="Primary key columns",
                input="text",
                required=False,
                placeholder="order_id  (comma-separated)",
            ),
            _ai_context_field(),
        ),
        ref_template="entity.{domain}.{name}",
        domain_source="domain_field",
        filename_template="{name}.py",
    ),
    "measure_column": ObjectKind(
        kind="measure_column",
        label="Measure (column)",
        description="Declare a row-level measure directly from one physical column.",
        fields=(
            Field(
                name="entity_ref",
                label="Entity ref",
                input="text",
                required=True,
                placeholder="entity.sales.orders",
            ),
            Field(
                name="name",
                label="Measure name",
                input="text",
                required=True,
                placeholder="amount",
            ),
            Field(
                name="column",
                label="Physical column",
                input="text",
                required=True,
                placeholder="amount",
            ),
            Field(
                name="additivity",
                label="Additivity",
                input="select",
                required=True,
                options=ADDITIVITIES,
                default="additive",
                help="Semi-additive requires a time axis and is not supported in this form yet.",
            ),
            Field(
                name="unit",
                label="Unit",
                input="text",
                required=False,
                placeholder="USD",
                help="UCUM token such as USD, CNY, %, or 1.",
            ),
            _ai_context_field(),
        ),
        ref_template="measure.{domain}.{entity_name}.{name}",
        domain_source="entity_ref",
        filename_template="{entity_name}__{name}.py",
    ),
    "dimension_column": ObjectKind(
        kind="dimension_column",
        label="Dimension (column)",
        description="Declare a categorical dimension directly from one physical column.",
        fields=(
            Field(
                name="entity_ref",
                label="Entity ref",
                input="text",
                required=True,
                placeholder="entity.sales.orders",
            ),
            Field(
                name="name",
                label="Dimension name",
                input="text",
                required=True,
                placeholder="region",
            ),
            Field(
                name="column",
                label="Physical column",
                input="text",
                required=True,
                placeholder="region",
            ),
            _ai_context_field(),
        ),
        ref_template="dimension.{domain}.{entity_name}.{name}",
        domain_source="entity_ref",
        filename_template="{entity_name}__{name}.py",
    ),
    "time_dimension_column": ObjectKind(
        kind="time_dimension_column",
        label="Time dimension (column)",
        description="Declare a time dimension directly from one physical column.",
        fields=(
            Field(
                name="entity_ref",
                label="Entity ref",
                input="text",
                required=True,
                placeholder="entity.sales.orders",
            ),
            Field(
                name="name",
                label="Time dimension name",
                input="text",
                required=True,
                placeholder="order_date",
            ),
            Field(
                name="column",
                label="Physical column",
                input="text",
                required=True,
                placeholder="order_date",
            ),
            Field(
                name="granularity",
                label="Granularity",
                input="select",
                required=True,
                options=GRANULARITIES,
                default="day",
                help="Finest grain at which queries are meaningful.",
            ),
            Field(
                name="is_default",
                label="Default time axis for this entity",
                input="checkbox",
                required=False,
            ),
            _ai_context_field(),
        ),
        ref_template="time_dimension.{domain}.{entity_name}.{name}",
        domain_source="entity_ref",
        filename_template="{entity_name}__{name}.py",
    ),
    "aggregate": ObjectKind(
        kind="aggregate",
        label="Metric: aggregate",
        description="Declare a tier-1 aggregate metric over a verified measure.",
        fields=(
            Field(
                name="measure_ref",
                label="Measure ref",
                input="text",
                required=True,
                placeholder="measure.sales.orders.amount",
            ),
            Field(
                name="name",
                label="Metric name",
                input="text",
                required=True,
                placeholder="revenue",
            ),
            Field(
                name="agg",
                label="Aggregation",
                input="select",
                required=True,
                options=AGGREGATIONS,
                default="sum",
            ),
            Field(
                name="unit",
                label="Unit",
                input="text",
                required=False,
                placeholder="USD",
            ),
            _ai_context_field(),
        ),
        ref_template="metric.{domain}.{name}",
        domain_source="measure_ref",
        filename_template="{name}.py",
    ),
    "count": ObjectKind(
        kind="count",
        label="Metric: count",
        description="Declare a tier-1 row-count metric over an entity.",
        fields=(
            Field(
                name="entity_ref",
                label="Entity ref",
                input="text",
                required=True,
                placeholder="entity.sales.orders",
            ),
            Field(
                name="name",
                label="Metric name",
                input="text",
                required=True,
                placeholder="order_count",
            ),
            _ai_context_field(),
        ),
        ref_template="metric.{domain}.{name}",
        domain_source="entity_ref",
        filename_template="{name}.py",
    ),
}


# Kinds that create their file directly inside models/semantic/<domain>/
# (as opposed to the domain object which creates _domain.py).
AUTHORING_KINDS = tuple(k for k in KINDS if k != "domain")


def supported_kind_names() -> tuple[str, ...]:
    return tuple(KINDS.keys())
