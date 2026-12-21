from __future__ import annotations

import json
import os
import re
import time


def separate_think_content(text: str) -> dict:
    if not text or not isinstance(text, str):
        return {"think": None, "answer": None}
    pattern = r"<think>(.*?)</think>\s*(.*)$"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        think_content = match.group(1).strip() if match.group(1) else None
        answer_content = match.group(2).strip() if match.group(2) else None
        return {"think": think_content, "answer": answer_content}
    return {"think": None, "answer": text.strip()}


def extract_json_from_markdown(markdown_content: str):
    patterns = [
        r"```json\n(.*?)\n```",
        r"```\n(.*?)\n```",
        r"`({.*?})`",
        r"({.*})",
    ]
    for pattern in patterns:
        match = re.search(pattern, markdown_content, re.DOTALL)
        if match:
            json_str = match.group(1).strip()
            try:
                return json.loads(json_str), json_str
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(markdown_content.strip()), markdown_content.strip()
    except json.JSONDecodeError:
        return None, markdown_content

def replace_with_retry(tmp, path, attempts: int = 50, delay: float = 0.02) -> None:
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay * (i + 1))
