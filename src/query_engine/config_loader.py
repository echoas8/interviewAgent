from __future__ import annotations

import os
from pathlib import Path
from typing import Any


CONFIG_DIR_ENV = "QUERY_ENGINE_CONFIG_DIR"


def load_yaml_config(
    filename: str,
    *,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    path = resolve_config_path(filename, config_dir=config_dir)

    with path.open("r", encoding="utf-8") as file:
        text = file.read()

    data = _load_yaml_text(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")

    return data


def resolve_config_path(
    filename: str,
    *,
    config_dir: str | Path | None = None,
) -> Path:
    if config_dir is not None:
        base_dir = Path(config_dir)
    elif env_config_dir := os.getenv(CONFIG_DIR_ENV):
        base_dir = Path(env_config_dir)
    else:
        base_dir = Path(__file__).resolve().parents[2] / "config"

    return base_dir / filename


def _load_yaml_text(text: str) -> Any:
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return _parse_simple_yaml(text)

    return yaml.safe_load(text)


def _parse_simple_yaml(text: str) -> Any:
    lines = _prepare_lines(text)
    if not lines:
        return {}

    value, index = _parse_block(lines, 0, lines[0].indent)
    if index != len(lines):
        line = lines[index]
        raise ValueError(f"Unexpected YAML content near line {line.number}: {line.text}")

    return value


class _YamlLine:
    def __init__(self, number: int, indent: int, text: str) -> None:
        self.number = number
        self.indent = indent
        self.text = text


def _prepare_lines(text: str) -> list[_YamlLine]:
    lines: list[_YamlLine] = []

    for number, raw_line in enumerate(text.splitlines(), start=1):
        raw_line = raw_line.rstrip()
        if not raw_line:
            continue

        stripped = raw_line.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw_line) - len(stripped)
        lines.append(_YamlLine(number=number, indent=indent, text=stripped))

    return lines


def _parse_block(
    lines: list[_YamlLine],
    index: int,
    indent: int,
) -> tuple[Any, int]:
    if index >= len(lines) or lines[index].indent < indent:
        return {}, index

    if lines[index].indent != indent:
        line = lines[index]
        raise ValueError(f"Unexpected indentation near line {line.number}: {line.text}")

    if lines[index].text.startswith("- "):
        return _parse_list(lines, index, indent)

    return _parse_mapping(lines, index, indent)


def _parse_mapping(
    lines: list[_YamlLine],
    index: int,
    indent: int,
) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}

    while index < len(lines):
        line = lines[index]
        if line.indent < indent:
            break
        if line.indent > indent:
            raise ValueError(f"Unexpected indentation near line {line.number}: {line.text}")
        if line.text.startswith("- "):
            break

        key, value = _split_key_value(line)
        index += 1

        if value is None:
            if index < len(lines) and lines[index].indent > indent:
                child, index = _parse_block(lines, index, lines[index].indent)
                result[key] = child
            else:
                result[key] = {}
        else:
            result[key] = _parse_scalar(value)

    return result, index


def _parse_list(
    lines: list[_YamlLine],
    index: int,
    indent: int,
) -> tuple[list[Any], int]:
    result: list[Any] = []

    while index < len(lines):
        line = lines[index]
        if line.indent < indent:
            break
        if line.indent != indent or not line.text.startswith("- "):
            break

        item_text = line.text[2:].strip()
        index += 1

        if not item_text:
            if index < len(lines) and lines[index].indent > indent:
                item, index = _parse_block(lines, index, lines[index].indent)
            else:
                item = None
        elif _find_unquoted_colon(item_text) != -1:
            item = {}
            key, value = _split_key_value(
                _YamlLine(line.number, line.indent, item_text)
            )
            if value is None:
                if index < len(lines) and lines[index].indent > indent:
                    child, index = _parse_block(lines, index, lines[index].indent)
                    item[key] = child
                else:
                    item[key] = {}
            else:
                item[key] = _parse_scalar(value)

            if index < len(lines) and lines[index].indent > indent:
                continuation, index = _parse_mapping(lines, index, lines[index].indent)
                item.update(continuation)
        else:
            item = _parse_scalar(item_text)

        result.append(item)

    return result, index


def _split_key_value(line: _YamlLine) -> tuple[str, str | None]:
    colon_index = _find_unquoted_colon(line.text)
    if colon_index == -1:
        raise ValueError(f"Expected key/value pair near line {line.number}: {line.text}")

    key = _parse_key(line.text[:colon_index].strip())
    value = _strip_inline_comment(line.text[colon_index + 1 :]).strip()

    return key, value or None


def _parse_key(value: str) -> str:
    parsed = _parse_scalar(value)
    if not isinstance(parsed, str):
        raise ValueError(f"YAML key must be a string: {value}")
    return parsed


def _parse_scalar(value: str) -> Any:
    value = _strip_inline_comment(value).strip()

    if not value:
        return ""

    if value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]

    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value


def _find_unquoted_colon(value: str) -> int:
    quote: str | None = None

    for index, character in enumerate(value):
        if character in {"'", '"'}:
            if quote == character:
                quote = None
            elif quote is None:
                quote = character
        elif character == ":" and quote is None:
            return index

    return -1


def _strip_inline_comment(value: str) -> str:
    quote: str | None = None

    for index, character in enumerate(value):
        if character in {"'", '"'}:
            if quote == character:
                quote = None
            elif quote is None:
                quote = character
        elif character == "#" and quote is None:
            return value[:index]

    return value
