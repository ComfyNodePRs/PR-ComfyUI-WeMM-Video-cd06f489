"""Split WeMM-Video model output into thinking and final answer.

With ``enable_thinking=True`` the chat template opens the assistant turn with
the literal think-open tag and the model writes its reasoning until it emits
its close tag — the 8-char short form (see CLOSE), verified on real runs —
then the answer. The tags are ordinary text (not special tokens), so the
split is a plain string operation done at the node level, which covers both
the transformers and GGUF backends.
"""

# Built by concatenation so the literal tag pair never appears verbatim in
# source (some tooling mangles it).
#
# Verified against real WeMM-Video runs (4B + 9B, user workflows): the model
# closes the thinking turn with the SHORT form (8 chars, see CLOSE),
# never the full 12-char form. The opener is template-injected into the
# prompt, so the raw continuation normally carries a bare closer with no
# opener.
OPEN = "<" + "thinking>"
CLOSE = "</" + "think>"
# Defensive: also accept the full-form closer if some checkpoint emits it.
_ALT_CLOSES = ("</" + "thinking>",)

_OPEN_LEN = len(OPEN)

# Some WeMM checkpoints reason behind a literal preamble and never emit the
# closing tag. Without a closer there is no answer boundary, so such output
# is treated as all-reasoning (mirrors the OPEN-without-CLOSE branch).
# Matched case-insensitively against the start of the raw output only.
_REASONING_PREAMBLES = ("thinking process",)


def _looks_like_reasoning(raw: str) -> bool:
    head = raw.lstrip().lower()
    return any(head.startswith(p) for p in _REASONING_PREAMBLES)


def split_thinking(raw: str, thinking_enabled: bool = False) -> tuple[str, str]:
    """Split raw model output into ``(thinking, text)``.

    - ``OPEN ... CLOSE``: content between the first pair, stripped, is the
      thinking; everything after the closer (stripped of surrounding
      whitespace) is the answer.
    - ``OPEN`` without a closer (truncated stream): remainder is thinking,
      the answer is empty.
    - ``CLOSE`` with no opener (defensive): text before it is thinking.
    - no closer but ``thinking_enabled``: with the toggle on the template
      opened a thinking turn, so a missing closer means the model never left
      reasoning mode — by contract the whole output is thinking and the
      answer is empty, whatever the style.
    - no tags but a reasoning preamble (``Thinking Process:`` ...): same as
      above, defensively (covers thinking-off runs where the model rambles).
    - otherwise: thinking is empty and the text is returned unchanged.
    """
    if not raw:
        return ("", "")

    close_idx, close_len = -1, 0
    for candidate in (CLOSE,) + _ALT_CLOSES:
        i = raw.find(candidate)
        if i != -1 and (close_idx == -1 or i < close_idx):
            close_idx, close_len = i, len(candidate)
    open_idx = raw.find(OPEN)

    if close_idx == -1:
        if open_idx != -1:
            return (raw[open_idx + _OPEN_LEN:].strip(), "")
        if thinking_enabled or _looks_like_reasoning(raw):
            return (raw.strip(), "")
        return ("", raw)

    if open_idx != -1 and open_idx < close_idx:
        thinking = raw[open_idx + _OPEN_LEN:close_idx].strip()
    else:
        thinking = raw[:close_idx].strip()
    text = raw[close_idx + close_len:].strip()
    return (thinking, text)
