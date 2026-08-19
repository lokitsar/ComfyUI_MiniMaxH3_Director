"""MiniMax H3 task_type labels and combo options (freeform Qwen prompts — no T5 system prefix)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskPromptSpec:
    key: str
    label: str
    system_prompt: str
    # Kept for backward compatibility with integrations that access this field.
    description_zh: str


TASK_PROMPT_SPECS: tuple[TaskPromptSpec, ...] = (
    TaskPromptSpec(
        "default",
        "General",
        "",
        "MiniMax H3 uses free-form Qwen3-VL prompts and does not require a T5 system prefix.",
    ),
    TaskPromptSpec(
        "t2v",
        "Text to Video",
        "",
        "Generate audio and video from text without a first frame or reference image.",
    ),
    TaskPromptSpec(
        "i2v",
        "Image to Video",
        "",
        "Generate audio and video from a first-frame image.",
    ),
    TaskPromptSpec(
        "fl2v",
        "First/Last Frame to Video",
        "",
        "Generate between optional first and last frame anchors.",
    ),
    TaskPromptSpec(
        "r2v",
        "Reference to Video",
        "",
        "Generate from grouped references: up to 9 images, 3 audio clips, and 3 videos per group. "
        "Use <Picture N>, <Video K>, and <Audio J> in prompts. Use v2v/rv2v for source-video editing.",
    ),
    TaskPromptSpec(
        "v2v",
        "Video to Video",
        "",
        "Edit an uploaded source video by timeline segment; each segment is supplied as <Video 1>.",
    ),
    TaskPromptSpec(
        "rv2v",
        "Reference Video Edit",
        "",
        "Edit a source-video timeline with optional reference images and audio. Each source segment is "
        "<Video 1>; use <Picture N> and <Audio J> for references. Without references this behaves like v2v.",
    ),
)

TASK_PROMPT_BY_KEY = {spec.key: spec for spec in TASK_PROMPT_SPECS}
HIDDEN_TASK_TYPE_KEYS: frozenset[str] = frozenset()


def task_type_option_label(spec: TaskPromptSpec) -> str:
    return f"{spec.key} — {spec.label}"


def task_type_combo_options() -> tuple[list[str], dict]:
    options = [
        task_type_option_label(spec)
        for spec in TASK_PROMPT_SPECS
        if spec.key not in HIDDEN_TASK_TYPE_KEYS and spec.key != "default"
    ]
    default_spec = TASK_PROMPT_BY_KEY["t2v"]
    return options, {
        "default": task_type_option_label(default_spec),
        "tooltip": (
            "MiniMax H3 supports t2v, i2v, fl2v, r2v, v2v, and rv2v. Prompts are sent directly "
            "to MiniMaxH3ImageToVideo or MiniMaxH3ReferenceToVideo. r2v uses <Picture N>; "
            "v2v/rv2v bind source segments as <Video 1>; rv2v may also use reference images."
        ),
    }


def resolve_task_key(task_type_value: str) -> str:
    value = task_type_value.split(",[object Object]", 1)[0].strip()
    if " · " in value:
        value = value.split(" · ", 1)[0].strip()
    for sep in (" — ", " —— ", " - ", " – "):
        if sep in value:
            return value.split(sep, 1)[0].strip()
    return value


def get_task_prompt_spec(task_type_value: str) -> TaskPromptSpec:
    key = resolve_task_key(task_type_value)
    return TASK_PROMPT_BY_KEY.get(key, TASK_PROMPT_BY_KEY["default"])


def apply_task_system_prompt(task_type_value: str, positive_prompt: str) -> str:
    """H3 nodes tokenize raw user prompt — no system prefix injection."""
    del task_type_value
    return positive_prompt
