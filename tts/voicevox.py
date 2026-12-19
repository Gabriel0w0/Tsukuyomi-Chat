import re
import asyncio
import logging
from typing import Optional, TYPE_CHECKING, Any

from config import TRANSLATE
from tts.client import TTS
from tts.translation import translate_to_japanese
from utils.file_cleanup import clean_old_audio_files

# 僅在型別檢查時匯入，避免執行時期循環引用
if TYPE_CHECKING:
    from app import MLXChatModel

# 取得應用程式共用的 Logger
logger = logging.getLogger("app")

# 初始化 TTS Client (Speaker ID 58: 猫使ビィ - 人見知り)
tts = TTS(speaker_id=58)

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


def _clean_japanese_tts_text(raw_text: str) -> str:
    """從 1B 翻譯輸出中擷取純淨的日文台詞，濾除英文說明、條列與括號備選句"""
    if not raw_text:
        return ""

    # 1. 先切掉 Explanation / Note 之後的整段解說
    text = _EXPLANATION_SPLIT_RE.split(raw_text)[0].strip()

    # 2. 逐行過濾，排除純角色標籤、Markdown 條列、純括號備選句與純英文行
    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        # 略過純括號備選句，例如 (わたし：...) 或 （...）
        if (s.startswith("(") and s.endswith(")")) or (s.startswith("（") and s.endswith("）")):
            continue
        # 略過 Markdown 條列或標題
        if s.startswith(("-", "*", "#")):
            continue
        # 移除行首角色前綴（若整行只有「月読：」則略過）
        s = _ROLE_PREFIX_RE.sub("", s).strip()
        if not s:
            continue
        # 移除外層引號
        s = s.strip("「」『』\"'“”")
        if not s:
            continue
        cleaned_lines.append(s)

    if not cleaned_lines:
        return raw_text.strip().splitlines()[0].strip()

    # 3. 優先保留包含日文假名的台詞行，避免混入偶發的純英文結語
    jp_lines = [ln for ln in cleaned_lines if _JAPANESE_CHAR_RE.search(ln)]
    target_lines = jp_lines if jp_lines else cleaned_lines[:1]

    # 通常只需保留第一句完整台詞（避免模型重複輸出多個版本）
    return target_lines[0].strip()


async def synthesize_with_translation(
    text: str,
    chat_model: Optional[Any] = None,
) -> Optional[str]:
    """
    整合翻譯與語音合成的非同步流程。
    1. 清洗文字 (移除情緒標籤)。
    2. (可選) 透過本機 MLX 模型翻譯成日文並過濾多餘解說。
    3. 呼叫 Voicevox 生成語音 (Async/HTTPX)。
    4. 背景觸發舊檔案清理 (Thread)。
    """
    # 1. 移除情緒標籤，只保留要唸出來的文字
    clean_text = re.sub(r"\[emotion:\w+\]", "", text).strip()

    if not clean_text:
        logger.warning("[TTS] 文字為空 (可能僅包含情緒標籤)，略過生成")
        return None

    logger.info(f"[TTS] 原始文字: {clean_text}")

    # 2. 執行翻譯 (非同步)
    if TRANSLATE and chat_model:
        try:
            translated_text = await translate_to_japanese(
                clean_text,
                role_style="可愛、撒嬌語氣",
                chat_model=chat_model,
            )
            cleaned_jp = _clean_japanese_tts_text(translated_text)
            logger.info(f"[TTS] 翻譯後文字 (清洗後): {cleaned_jp}")
            if cleaned_jp:
                clean_text = cleaned_jp
        except Exception as e:
            logger.error(f"[TTS] 翻譯過程發生錯誤，將使用原文生成: {e}")

    # 3. 執行語音合成 (非同步 HTTPX)
    try:
        url = await tts.synthesize_to_file(clean_text)
    except Exception as e:
        logger.error(f"[TTS] Voicevox 生成失敗: {e}")
        return None

    # 4. 背景清理舊語音檔
    asyncio.create_task(asyncio.to_thread(clean_old_audio_files, max_files=20))

    return url