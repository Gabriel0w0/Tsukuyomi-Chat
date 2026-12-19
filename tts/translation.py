import asyncio
import logging
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app import MLXChatModel

logger = logging.getLogger("app")

_EXPLANATION_SPLIT_RE = re.compile(
    r"(?:\*\*?\s*explanation|\bexplanation\s*[:：]|\bnotes?\s*[:：]|翻譯說明|說明\s*[:：]|備註\s*[:：])",
    re.IGNORECASE,
)
_ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:月読|月讀|月讀醬|ツクヨミ|わたし|私|Tsukuyomi|Assistant)\s*[:：]\s*",
    re.IGNORECASE,
)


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

        # 基礎清洗：截斷任何意外附帶的解說，只留第一行純日文台詞
        cleaned = _EXPLANATION_SPLIT_RE.split(result_text or "")[0].strip()
        first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
        first_line = _ROLE_PREFIX_RE.sub("", first_line).strip()
        first_line = first_line.strip("「」『』\"'“”")

        return first_line or clean_input
    except Exception as e:
        logger.error(f"[Translation Error] {e}")
        return clean_input