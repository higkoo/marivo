"""marivo-web — FastAPI app for visually authoring marivo semantic objects.

Run from the web/ directory against a marivo project:

    cd /workspace/web
    MARIVO_PROJECT_ROOT=/path/to/marivo/project \
        /workspace/.venv/bin/python -m uvicorn app:app --reload

The app only reads/writes files under <project_root>/models/semantic/ and
never touches marivo internals directly; every authored object is verified
through the public ms.load() + ms.verify_object() surface.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import marivo_io as mio
from schema import KINDS, supported_kind_names

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="marivo-web", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


def _split_filter(value: object, sep: str = " ") -> list[str]:
    return str(value).split(sep) if value else []


TEMPLATES.env.filters["split"] = _split_filter


def _ctx(request: Request, **extra: object) -> dict[str, object]:
    root = mio.resolve_project_root()
    ctx: dict[str, object] = {
        "project_root": str(root) if root else None,
        "kinds": list(KINDS.values()),
        "kind_names": supported_kind_names(),
    }
    ctx.update(extra)
    return ctx


def _render(
    request: Request,
    name: str,
    *,
    status_code: int = 200,
    **extra: object,
) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(
        request,
        name,
        _ctx(request, **extra),
        status_code=status_code,
    )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    root = mio.resolve_project_root()
    if root is None:
        return _render(request, "no_project.html")
    outcome = mio.load_catalog(root)
    counts: dict[str, int] = {}
    if outcome.catalog is not None:
        for kind in ("domain", "entity", "dimension", "time_dimension", "measure", "metric", "relationship"):
            counts[kind] = len(mio.list_objects(outcome, kind))
    return _render(
        request,
        "index.html",
        outcome=outcome,
        counts=counts,
        domains=mio.list_domains(outcome),
    )


@app.get("/objects/{kind}", response_class=HTMLResponse)
async def objects(request: Request, kind: str) -> HTMLResponse:
    if kind not in KINDS:
        return _not_found(request, f"Unknown kind: {kind}")
    root = mio.resolve_project_root()
    if root is None:
        return _render(request, "no_project.html")
    outcome = mio.load_catalog(root)
    items = mio.list_objects(outcome, kind)
    return _render(
        request,
        "objects.html",
        kind=kind,
        kind_label=KINDS[kind].label,
        items=items,
        outcome=outcome,
    )


@app.get("/objects/{kind}/{ref:path}", response_class=HTMLResponse)
async def object_detail(request: Request, kind: str, ref: str) -> HTMLResponse:
    if kind not in KINDS:
        return _not_found(request, f"Unknown kind: {kind}")
    root = mio.resolve_project_root()
    if root is None:
        return _render(request, "no_project.html")
    outcome = mio.load_catalog(root)
    obj = mio.get_object(outcome, ref)
    if obj is None:
        return _not_found(request, f"Object not found: {ref}")
    return _render(request, "detail.html", kind=kind, obj=obj, outcome=outcome)


@app.get("/new/{kind}", response_class=HTMLResponse)
async def new_form(request: Request, kind: str) -> HTMLResponse:
    kind_obj = mio.get_kind(kind)
    if kind_obj is None:
        return _not_found(request, f"Unknown kind: {kind}")
    root = mio.resolve_project_root()
    domains: list[str] = []
    if root is not None:
        outcome = mio.load_catalog(root)
        domains = mio.list_domains(outcome)
    return _render(
        request,
        "new.html",
        kind_obj=kind_obj,
        domains=domains,
        errors=[],
        values={},
    )


@app.post("/new/{kind}", response_class=HTMLResponse)
async def new_create(request: Request, kind: str) -> HTMLResponse:
    kind_obj = mio.get_kind(kind)
    if kind_obj is None:
        return _not_found(request, f"Unknown kind: {kind}")
    form = await request.form()
    data: dict[str, str] = {}
    for key, value in form.multi_items():
        data[key] = str(value)

    root = mio.resolve_project_root()
    if root is None:
        return _render(request, "no_project.html")

    outcome = mio.write_and_verify(kind_obj, data, root)
    is_htmx = request.headers.get("HX-Request") == "true"

    if outcome.status == "error":
        # Re-render the form with validation errors and the submitted values.
        domains = mio.list_domains(mio.load_catalog(root))
        return _render(
            request,
            "new.html",
            kind_obj=kind_obj,
            domains=domains,
            errors=outcome.errors,
            values=data,
        )

    if is_htmx:
        return _render(request, "result_card.html", outcome=outcome, kind_obj=kind_obj)
    return _render(request, "result.html", outcome=outcome, kind_obj=kind_obj)


@app.post("/delete", response_class=HTMLResponse)
async def delete(domain: str = Form(...), filename: str = Form(...), kind: str = Form(...)) -> RedirectResponse:
    root = mio.resolve_project_root()
    if root is not None:
        mio.delete_authored_file(root, domain, filename)
    return RedirectResponse(url=f"/objects/{kind}", status_code=303)


def _not_found(request: Request, message: str) -> HTMLResponse:
    return _render(request, "error.html", status_code=404, message=message)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False, app_dir=str(BASE_DIR))
