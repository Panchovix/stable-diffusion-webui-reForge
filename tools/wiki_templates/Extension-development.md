<!-- content -->

## Extension routes

The core sets route dependencies on the FastAPI app before `on_app_started`. Choose the policy that matches your endpoint.

| Endpoint | Host policy |
| --- | --- |
| REST client under `/sdapi/v1/` | `app.state.reforge_api_dependencies` follows `--api-auth`. |
| Helper for a WebUI control | `app.state.reforge_ui_dependencies` uses the WebUI session when Gradio authentication is enabled. |

An empty dependency tuple means the corresponding service is available without authentication. If the attribute is absent, skip registration. This covers disabled services and older hosts. Developers can follow this pattern for a read-only API endpoint.

```python
def on_app_started(demo, app):
    deps = getattr(app.state, "reforge_api_dependencies", None)
    if deps is None:
        return

    @app.get("/sdapi/v1/example/status", dependencies=deps)
    def get_status():
        return {"ready": True}
```

[Current compatibility](@wiki/Extensions) · [Earlier extension tests](@wiki/Extension-verification)
