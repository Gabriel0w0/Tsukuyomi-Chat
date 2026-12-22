import asyncio
import logging
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlx_engine import MLXChatModel

logger = logging.getLogger("app")

# 攔截 1B 翻譯模型常附帶的英文解釋、備註與角色前綴
_EXPLANATION_SPLIT_RE = re.compile(
    r"(?:\*\*?\s*explanation|\bexplanation\s+of\b|\bexplanation\s*[:：]|\bnotes?\s*[:：]|翻譯說明|說明\s*[:：]|備註\s*[:：])",
    re.IGNORECASE,
)
_ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:月読|月讀|月讀醬|ツクヨミ|わたし|私|Tsukuyomi|Assistant)\s*[:：]\s*",
    re.IGNORECASE,
)
_JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")


def clean_japanese_tts_text(raw_text: str) -> str:
    """從 1B 翻譯輸出中擷取純淨的日文台詞，濾除英文說明、條列與括號備選句"""
    if not raw_text:
        return ""

    # 1. 先切掉 Explanation / Note 之後的整段解說
    text = _EXPLANATION_SPLIT_RE.split(raw_text)[0].strip()

    # 2. 逐行過濾，排除純角色標籤、Markdown 條列與純括號備選句
    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if (s.startswith("(") and s.endswith(")")) or (s.startswith("（") and s.endswith("）")):
            continue
        if s.startswith(("-", "*", "#")):
            continue
        s = _ROLE_PREFIX_RE.sub("", s).strip()
        if not s:
            continue
        s = s.strip("「」『』\"'“”")
        if not s:
            continue
        cleaned_lines.append(s)

    if not cleaned_lines:
        first_raw = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
        return first_raw

    # 3. 優先保留包含日文假名的台詞行，避免混入偶發的純英文結語
    jp_lines = [ln for ln in cleaned_lines if _JAPANESE_CHAR_RE.search(ln)]
    target_lines = jp_lines if jp_lines else cleaned_lines[:1]
    return target_lines[0].strip()


async def translate_to_japanese(
    text: str,
    role_style: str = "可愛女僕、撒嬌語氣",
    chat_model: Any = None,
) -> str:
    if not text or not text.strip():
        return ""
    if chat_model is None:
        return text

    clean_input = text.strip()

    # 依原文字數動態限制最大輸出長度，避免 1B 模型輸出過長導致截斷
    dynamic_max_tokens = min(192, max(48, len(clean_input) * 2 + 24))

    messages = [
        {
            "role": "system",
            "content": (
                "あなたは中国語のセリフを自然な日本語に翻訳する専用ツールです。"
                f"口調は「{role_style}」にし、一人称は「私」または「月読」、相手の呼称は「ご主人様」を使ってください。"
                "翻訳結果の日本語セリフ1行のみを出力し、説明・解説・括弧・英語・話者名は一切出力しないでください。"
            ),
        },
        {"role": "user", "content": "早安呢，主人！今天也要元氣滿滿喔～"},
        {"role": "assistant", "content": "おはようございます、ご主人様！今日も元気いっぱいに過ごしましょうね～"},
        {"role": "user", "content": clean_input},
    ]

    try:
        result_text = await asyncio.to_thread(
            chat_model.invoke,
            messages,
            max_tokens=dynamic_max_tokens,
            temperature=0.1,
        )
        cleaned = clean_japanese_tts_text(result_text or "")
        return cleaned or clean_input
    except Exception as e:
        logger.error(f"[Translation Error] {e}")
        return clean_input