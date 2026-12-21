"""Print the library report JSON Schema without calling a provider."""

import json

from app.llm.extraction import LibraryReport

if __name__ == "__main__":
    schema = LibraryReport.model_json_schema()
    print(json.dumps(schema, indent=2))
