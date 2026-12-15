"""Form widgets made from the field tables: one widget per Field, and reading back what was typed.

Every edit goes straight into the config dict. Text that is not valid data is stored as the
text itself, so validation reports it like any other wrong value.
"""

import ast
import html
import json

import panel as pn

from ..saved_runs import json_safe

PYTHON_ONLY = ("callable", "object")   # kinds that only Python code can set
MULTI_LINE = ("points", "list", "dict")
HELP_STYLE = {"color": "#4b5968", "font-size": "13px"}
ERROR_STYLE = {"color": "#9b2218", "font-size": "13px"}
BOX_STYLE = {"border": "1px solid #dde3ea", "border-radius": "6px", "padding": "4px 8px", "margin": "4px",
             "background": "white", "box-shadow": "0 1px 3px rgba(16, 42, 67, 0.08)"}  # a card on the grey page
INNER_STYLE = {"background": "#f5f7f9", "border-radius": "6px", "padding": "4px 8px", "margin": "4px"}
LEVEL_STYLES = {"error": {"background": "#fcebe9", "border-radius": "6px", "padding": "4px 8px"},
                "warning": {"background": "#fff3d6", "border-radius": "6px", "padding": "4px 8px"}}
OK_STYLE = {"background": "#e5f3e9", "color": "#1d6234", "border-radius": "6px", "padding": "4px 8px"}


def path_text(path):
    """('objective', 'terms', 0, 'weight') -> 'objective.terms[0].weight', as validation names it."""
    text = ""
    for key in path:
        text += f"[{key}]" if isinstance(key, int) else (f".{key}" if text else key)
    return text


def get_path(config, path):
    value = config
    for key in path:
        try:
            value = value[key]
        except (KeyError, IndexError, TypeError):
            return None
    return value


def set_path(config, path, value):
    """Set the value at path, adding dicts on the way. None removes the key, so its default applies."""
    *parents, last = path
    target = config
    for key in parents:
        if isinstance(target, dict) and not isinstance(target.get(key), (dict, list)):
            target[key] = {}
        target = target[key]
    if value is None and isinstance(target, dict):
        target.pop(last, None)
    else:
        target[last] = value


def parse(text):
    """Typed text as data: JSON or a Python literal, else the text itself. Empty means not set."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return text


def to_text(value):
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(json_safe(value))


def issue_text(issue):
    return f"{issue.level.title()}: {issue.message}" + (f" Fix: {issue.fix}" if issue.fix else "")


def text_pane(text, style=None):
    return pn.pane.HTML(html.escape(text), styles=style or {}, margin=(0, 10), sizing_mode="stretch_width")


def field_widget(field, value, on_change):
    """The widget for one Field, showing value; on_change gets the new value, None for 'not set'."""
    label = f"{field.name} (required)" if field.required else field.name
    if field.kind in PYTHON_ONLY:
        return pn.widgets.TextInput(label=label, value=to_text(value), placeholder="Python object: set it in code",
                                    disabled=True, sizing_mode="stretch_width")
    if field.kind == "boolean":
        widget = pn.widgets.Checkbox(label=field.name, value=bool(field.default if value is None else value))
        widget.param.watch(lambda event: on_change(event.new), "value")
        return widget
    if field.kind in ("choice", "name_or_object"):
        unset = f"default: {field.default}" if field.default is not None else "not set"
        options = {unset: "", **{str(choice): choice for choice in field.choices}}
        if isinstance(value, str) and value not in field.choices:
            options[value] = value  # keep an unknown name visible; validation says what is wrong
        widget = pn.widgets.Select(label=label, options=options, value=value if isinstance(value, str) else "",
                                   sizing_mode="stretch_width")
        widget.param.watch(lambda event: on_change(event.new or None), "value")
        return widget
    if field.default is not None:
        placeholder = f"default: {to_text(field.default)}"
    else:
        placeholder = "required" if field.required else "not set"
    widget_class = pn.widgets.TextAreaInput if field.kind in MULTI_LINE else pn.widgets.TextInput
    widget = widget_class(label=label, value=to_text(value), placeholder=placeholder, sizing_mode="stretch_width")
    widget.param.watch(lambda event: on_change(parse(event.new)), "value_input")
    return widget


def box(*objects, styles=INNER_STYLE):
    return pn.Column(*objects, sizing_mode="stretch_width", styles=styles)


# Every tab is built the same way: a grey line saying what it is for, then titled columns side by side.

def title(text):
    return pn.pane.HTML(f"<h3 style='margin:6px 0 2px'>{html.escape(text)}</h3>", sizing_mode="stretch_width")


def column(heading, *objects, main=False, **sizes):
    """A titled box; the main one takes the width the others leave (flex basis 0, so they share a row)."""
    styles = {"flex": "1 1 0", **BOX_STYLE} if main else BOX_STYLE
    return pn.Column(title(heading), *objects, sizing_mode="stretch_width", styles=styles, **sizes)


def page(intro, *columns):
    return pn.Column(text_pane(intro, HELP_STYLE), pn.FlexBox(*columns, flex_wrap="wrap", sizing_mode="stretch_width"),
                     sizing_mode="stretch_width", margin=(8, 0, 0, 0))


class Form:
    """The widgets of one Setup section, with a line under each field that shows its issues.

    on_edit() is called after a value changed; on_rebuild() after a change that alters which
    fields the section has, such as another optimizer.
    """

    def __init__(self, config, on_edit, on_rebuild, locked=False):
        self.config, self.on_edit, self.on_rebuild = config, on_edit, on_rebuild
        self.locked = locked
        self.editors = []    # every widget the user may change; disabled while a job runs
        self.markers = {}    # path text -> the issue line under that field

    def editor(self, widget):
        widget.disabled = self.locked
        self.editors.append(widget)
        return widget

    def button(self, name, action, **options):
        """A button that changes the section's structure, then rebuilds it."""
        button = self.editor(pn.widgets.Button(label=name, **options))

        def clicked(event):
            action()
            self.on_rebuild()

        button.on_click(clicked)
        return button

    def field(self, field, path, show_help=True):
        def changed(value):
            set_path(self.config, path, value)
            self.on_edit()

        widget = field_widget(field, get_path(self.config, path), changed)
        if not widget.disabled:
            self.editor(widget)
        marker = text_pane("", ERROR_STYLE)
        marker.visible = False
        self.markers[path_text(path)] = marker
        parts = [widget, text_pane(field.help, HELP_STYLE)] if show_help else [widget]
        return pn.Column(*parts, marker, sizing_mode="stretch_width", margin=(0, 0, 10, 0))

    def fields(self, fields, path, also_known=()):
        """One field per Field, plus a Remove button for each key the config has but the table lacks."""
        known = {field.name for field in fields} | set(also_known)
        values = get_path(self.config, path)
        rows = [self.field(field, (*path, field.name)) for field in fields]
        for key in list(values) if isinstance(values, dict) else []:
            if key not in known:
                rows.append(self.unknown_key(path, key))
        return rows

    def unknown_key(self, path, key):
        def remove():
            get_path(self.config, path).pop(key, None)

        message = text_pane(f"{path_text((*path, key))} is not a setting here.", ERROR_STYLE)
        return pn.Row(message, self.button("Remove", remove), sizing_mode="stretch_width")

    def show_issues(self, issues):
        for path, marker in self.markers.items():
            found = [issue for issue in issues if issue.path == path]
            marker.object = "<br>".join(html.escape(issue_text(issue)) for issue in found)
            marker.visible = bool(found)
