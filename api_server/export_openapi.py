"""Print the OpenAPI contract: ``python -m api_server.export_openapi > openapi.json``.

Not committed on purpose (it is generated); a running server also serves it at
``/openapi.json``.
"""
import json

from .config import Settings
from .main import create_app

if __name__ == "__main__":
    print(json.dumps(create_app(Settings()).openapi(), indent=2, sort_keys=True))
