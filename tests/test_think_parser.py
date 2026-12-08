from think_parser import OPEN, CLOSE, split_thinking

def test_thinking_and_text():
    raw = f"{OPEN}Let me look...\n{CLOSE}\nThe video shows a dog."
    thinking, text = split_thinking(raw)
    assert thinking == "Let me look..."
    assert text == "The video shows a dog."

def test_no_thinking_tags():
    raw = "Just a plain answer."
    assert split_thinking(raw) == ("", "Just a plain answer.")

def test_thinking_disabled_template_block():
    # Template emits an empty think block before the answer.
    raw = f"{OPEN}\n{CLOSE}\n\nA plain answer."
    assert split_thinking(raw) == ("", "A plain answer.")

def test_unclosed_thinking():
    raw = f"{OPEN}I was still thinking and got cut off"
    assert split_thinking(raw) == ("I was still thinking and got cut off", "")

def test_lone_closing_tag():
    raw = f"stray thought\n{CLOSE}\nA plain answer."
    assert split_thinking(raw) == ("stray thought", "A plain answer.")

def test_multiple_blocks_take_first():
    raw = f"{OPEN}first{CLOSE}\n{OPEN}second{CLOSE}\ntail"
    thinking, text = split_thinking(raw)
    assert thinking == "first"
    assert text == f"{OPEN}second{CLOSE}\ntail"

def test_whitespace_stripped():
    raw = f"   \n{OPEN}think \n\n\n{CLOSE}\nanswer text"
    thinking, text = split_thinking(raw)
    assert thinking == "think"
    assert text == "answer text"

def test_empty_string():
    assert split_thinking("") == ("", "")

def test_reasoning_preamble_without_close_tag():
    # WeMM sometimes reasons behind a literal "Thinking Process:" preamble
    # and never emits the closing tag; with no boundary available the whole
    # output is reasoning and the answer stays empty.
    raw = "Thinking Process:\n\n1.  Analyze the Request\n2.  Answer: 2\n\n2"
    assert split_thinking(raw) == (raw.strip(), "")

def test_reasoning_preamble_detection_tolerant():
    # Leading whitespace and casing must not defeat the preamble check.
    raw = "  thinking process:\nblah blah"
    assert split_thinking(raw) == (raw.strip(), "")

def test_preamble_phrase_mid_text_is_not_reasoning():
    # The phrase only counts at the very start; an answer merely mentioning
    # it stays in text.
    raw = "The result is 2. Thinking Process: was mentioned in the question."
    assert split_thinking(raw) == ("", raw)

def test_unclosed_output_is_all_thinking_when_enabled():
    # thinking on + no closer anywhere => the model never left the thinking
    # turn, so by contract the whole output is reasoning — any style, no
    # preamble to guess from.
    raw = "1. **整体氛围**：田园意境，音乐轻快。"
    assert split_thinking(raw, thinking_enabled=True) == (raw.strip(), "")

def test_plain_answer_untouched_when_disabled():
    raw = "天空是蓝色的。"
    assert split_thinking(raw) == ("", raw)
    assert split_thinking(raw, thinking_enabled=False) == ("", raw)

def test_closed_split_unaffected_by_flag():
    raw = f"{OPEN}step by step{CLOSE}\nThe answer is 42."
    assert split_thinking(raw, thinking_enabled=True) == ("step by step", "The answer is 42.")

def test_short_closer_is_the_real_boundary():
    # Real WeMM-Video behavior (verified on 4B/9B user runs): the model
    # closes with the 8-char short tag, and the opener lives in the prompt,
    # so the raw continuation carries a bare closer with no opener.
    raw = "1. **整体氛围**：田园意境，音乐轻快。" + chr(60) + "/" + "think" + chr(62) + "这是一段充满诗意的古风短视频。"
    assert split_thinking(raw, thinking_enabled=True) == (
        "1. **整体氛围**：田园意境，音乐轻快。",
        "这是一段充满诗意的古风短视频。")

def test_short_closer_works_even_with_flag_off():
    raw = "reasoning" + chr(60) + "/" + "think" + chr(62) + "answer"
    assert split_thinking(raw) == ("reasoning", "answer")

def test_full_form_closer_is_still_recognized():
    # Defensive alt: the full 12-char closer also splits.
    alt = chr(60) + "/" + "thinking" + chr(62)
    raw = "thinking stuff" + alt + "answer"
    assert split_thinking(raw) == ("thinking stuff", "answer")
