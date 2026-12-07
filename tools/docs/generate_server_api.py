#!/usr/bin/env python3
"""Generate api.md from server_contract.json.

Normal C++ builds do not use this generator.
Run with --check to reject stale generated files without modifying them.
"""
import argparse
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[2] / "app" / "server"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_contract():
    return json.loads((ROOT / "server_contract.json").read_text(encoding="utf-8"),
                      object_pairs_hook=unique_keys)


def resolve(document, value):
    if "$ref" not in value:
        return value
    ref = value["$ref"]
    if not ref.startswith("#/"):
        raise ValueError(f"only bundled local references are supported: {ref}")
    target = document
    for part in ref[2:].split("/"):
        target = target[part.replace("~1", "/").replace("~0", "~")]
    return {**target, **{k: v for k, v in value.items() if k != "$ref"}}


def schema_type(value):
    if "$ref" in value:
        name = value["$ref"].rsplit("/", 1)[-1]
        return f"[{name}](#schema-{name.lower()})"
    if "oneOf" in value or "anyOf" in value:
        return " or ".join(schema_type(v) for v in value.get("oneOf", value.get("anyOf", [])))
    if "allOf" in value:
        return " + ".join(schema_type(v) for v in value["allOf"])
    if "const" in value and "type" not in value:
        return "boolean" if isinstance(value["const"], bool) else "string" if isinstance(value["const"], str) else "number"
    kind = value.get("type", "any")
    if isinstance(kind, list):
        return " or ".join(kind)
    if kind == "array":
        return "array of " + schema_type(value.get("items", {}))
    return kind


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def properties(document, schema):
    schema = resolve(document, schema)
    fields = {}
    required = set(schema.get("required", []))
    for parent in schema.get("allOf", []):
        more, needs = properties(document, parent)
        fields.update(more)
        required.update(needs)
    fields.update(schema.get("properties", {}))
    return fields, required


def field_table(document, schema):
    fields, required = properties(document, schema)
    if not fields:
        return []
    lines = ["| Field | Type | Required | Description |", "|---|---|---|---|"]
    for name, value in fields.items():
        definition = resolve(document, value)
        description = definition.get("description", "")
        for key, label in [("default", "Default"), ("enum", "Values"), ("minimum", "Minimum"),
                           ("maximum", "Maximum"), ("exclusiveMinimum", "Greater than"),
                           ("const", "Value"), ("maxLength", "Maximum length"), ("minItems", "Minimum items")]:
            if key in definition:
                description += f" {label}: `{json.dumps(definition[key], ensure_ascii=False)}`."
        lines.append(f"| `{name}` | {schema_type(value)} | {'Yes' if name in required else 'No'} | {cell(description.strip())} |")
    return lines + [""]


def render(document):
    lines = ["<!-- Generated from server_contract.json by tools/docs/generate_server_api.py. Do not edit directly. -->", "",
             "# Server API Reference", "", document["info"]["description"].strip(), "", "## Contents", ""]
    operations = []
    for path, item in document["paths"].items():
        for method, operation in item.items():
            if method not in {"get", "post", "options", "put", "delete", "patch", "head"}:
                continue
            title = f"{method.upper()} {path}"
            anchor = re.sub(r"[^a-z0-9_-]", "", title.lower().replace(" ", "-"))
            lines.append(f"- [{title}](#{anchor})")
            operations.append((method, path, operation))
    lines += ["", "- [Shared schemas](#shared-schemas)", ""]
    for method, path, operation in operations:
        if operation.get("x-doc-anchor"):
            lines += [f'<a id="{operation["x-doc-anchor"]}"></a>', ""]
        lines += [f"## `{method.upper()} {path}`", "", operation.get("description", operation["summary"]).strip(), ""]
        if operation.get("parameters"):
            lines += ["### Parameters", "", "| Name | Location | Required | Type | Description |", "|---|---|---|---|---|"]
            for param in operation["parameters"]:
                p = resolve(document, param)
                desc = p.get("description", "")
                for key, label in [("default", "Default"), ("enum", "Values"),
                                   ("minimum", "Minimum"), ("maximum", "Maximum")]:
                    if key in p["schema"]:
                        desc += f" {label}: `{json.dumps(p['schema'][key])}`."
                lines.append(f"| `{p['name']}` | {p['in']} | {'Yes' if p.get('required') else 'No'} | {schema_type(p['schema'])} | {cell(desc)} |")
            lines.append("")
        if "requestBody" in operation:
            body = resolve(document, operation["requestBody"])
            for media, entry in body["content"].items():
                lines += [f"### Request: `{media}`", "", f"Schema: {schema_type(entry['schema'])}. Body required: {'yes' if body.get('required') else 'no'}.", ""]
                lines += field_table(document, entry["schema"])
        lines += ["### Responses", "", "| Status | Content type | Schema | Description |", "|---|---|---|---|"]
        for status, response in operation["responses"].items():
            response = resolve(document, response)
            content = response.get("content", {})
            if not content:
                lines.append(f"| {status} | — | — | {cell(response['description'])} |")
            for media, entry in content.items():
                lines.append(f"| {status} | `{media}` | {schema_type(entry.get('schema', {}))} | {cell(response['description'])} |")
        lines.append("")
        for status, response in operation["responses"].items():
            response = resolve(document, response)
            if response.get("headers"):
                lines += [f"Response headers ({status}):", ""]
                for name, header in response["headers"].items():
                    lines.append(f"- `{name}`: {header.get('description', '')}")
                lines.append("")
        if "x-sse-events" in operation:
            lines += ["### SSE event payloads", "", "Each frame is `data: <JSON>` followed by a blank line. See the operation description for completion and error rules.", ""]
            lines += [f"- {schema_type(v)}" for v in operation["x-sse-events"]] + [""]
    lines += ["## Shared schemas", ""]
    for name, schema in document["components"]["schemas"].items():
        lines += [f'<a id="schema-{name.lower()}"></a>', "", f"### {name}", ""]
        if schema.get("description"):
            lines += [schema["description"].strip(), ""]
        lines += [f"Type: {schema_type(schema)}.", ""]
        lines += field_table(document, schema)
        if "examples" in schema:
            for example in schema["examples"]:
                lines += ["```json", json.dumps(example, indent=2, ensure_ascii=False), "```", ""]
    return "\n".join(lines).rstrip() + "\n"


def generate(check=False):
    document = load_contract()
    # Resolve every reference before generating the Markdown reference.
    def visit(value):
        if isinstance(value, dict):
            if "$ref" in value:
                resolve(document, value)
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(document)
    outputs = {ROOT / "api.md": render(document)}
    stale = []
    for path, expected in outputs.items():
        if check:
            if not path.exists() or path.read_bytes() != expected.encode("utf-8"):
                stale.append(path.name)
        else:
            path.write_bytes(expected.encode("utf-8"))
    if stale:
        raise ValueError(
            "stale generated files: " + ", ".join(stale) + ". "
            "Do not edit app/server/api.md directly. "
            "Make API documentation changes in app/server/server_contract.json, "
            "then run python tools/docs/generate_server_api.py from the repository root "
            "and include the regenerated app/server/api.md in your change.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        generate(args.check)
    except (ValueError, KeyError) as error:
        sys.exit(str(error))
