"""JSON-serialisable props for ActionForm."""
from domain.msm import forms


def build(form: dict, action_id: str | None = None) -> dict:
    schema = form["schema"]
    return {"kind": form["kind"], "title": schema["title"], "fields": schema["fields"],
            "initial": form.get("initial") or {}, "errors": form.get("errors") or {},
            "action_id": action_id, "submit_label": "Cập nhật thẻ" if action_id else "Xem trước",
            "cancel_label": "Huỷ"}


def build_for_card(preview: dict) -> dict | None:
    initial = forms.initial_from_card(preview)
    if initial is None:
        return None
    kind, values = initial
    return build({"kind": kind, "schema": forms.form_schema(kind), "initial": values},
                 action_id=preview.get("action_id"))
