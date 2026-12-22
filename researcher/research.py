# -*- coding: utf-8 -*-
"""
研究報告生成主程式
版本：v2.2.0 (跨平台 MLX / CUDA 相容與執行緒安全強化)
"""

import os
import re
import html
import logging
import threading
from datetime import datetime
from typing import Any, List, Tuple, Optional, Callable, Dict

try:
    from researcher.rag_pipeline import RAGPipeline
except ImportError:
    from rag_pipeline import RAGPipeline

from mlx_engine import MLXChatModel, get_shared_llm
import researcher.parsers as parsers

logger = logging.getLogger("research")

# ========================================
# 參數
# ========================================

OUTLINE_TEMPERATURE = 0.15
CONTENT_TEMPERATURE = 0.3

CONTENT_LENGTH_NORMAL = 2048
CONTENT_LENGTH_NESTED = 1024

DUPLICATE_CHECK_LENGTH = 100
DUPLICATE_THRESHOLD = 2
DUPLICATE_RECENT_WINDOW = 5000

MIN_CONTEXT_LENGTH = 30
FORCE_GENERATION_THRESHOLD = 500

MAX_RESULTS = 20

REMOVE_PATTERNS = [
    re.compile(r"本章將.*?介紹"),
    re.compile(r"將詳細介紹"),
    re.compile(r"本研究旨在"),
    re.compile(r"以期.*"),
    re.compile(r"包括.*"),
    re.compile(r"涉及.*"),
    re.compile(r"等$"),
]


def _normalize_model_arg(model_name: Optional[str]) -> Optional[str]:
    """過濾舊版 Ollama 格式 (如 ministral-3:3b)，但保留 HuggingFace ID 與 Windows 磁碟機路徑"""
    if not model_name or not model_name.strip():
        return None
    s = model_name.strip()
    if ":" in s and not re.match(r"^[a-zA-Z]:[\\/]", s):
        return None
    return s


# ========================================
# 相容性介面 (供 researcher/service.py 匯入使用)
# ========================================

def get_content_llm(model_name: Optional[str] = None, is_nested: bool = False) -> MLXChatModel:
    model_name = _normalize_model_arg(model_name)
    # max_tokens 改為每次呼叫時傳入 (見 generate_content_with_fallback)，避免改動共用模型的預設值
    return get_shared_llm(
        model_name_or_path=model_name,
        temperature=CONTENT_TEMPERATURE,
    )


def get_outline_llm(model_name: Optional[str] = None) -> MLXChatModel:
    model_name = _normalize_model_arg(model_name)
    return get_shared_llm(
        model_name_or_path=model_name,
        temperature=OUTLINE_TEMPERATURE,
    )


# ========================================
# 工具類別與函數區塊
# ========================================

class _CachedRetriever:
    """輕量級檢索結果快取包裝器：避免階段 1 檢索完後，pipeline 內部又重複檢索一次"""
    def __init__(self, docs: list):
        self.docs = docs

    def invoke(self, query: str) -> list:
        return self.docs

    def get_relevant_documents(self, query: str) -> list:
        return self.docs


def enhance_search_query(subsection: str, main_topic: str) -> str:
    if ":" in subsection or "：" in subsection:
        title_part = re.split("[：:]", subsection)[0].strip()
    else:
        title_part = subsection.strip()

    for pattern in REMOVE_PATTERNS:
        title_part = pattern.sub("", title_part)

    remove_words = ["分析", "討論", "評估", "預測", "說明", "介紹", "概述", "研究", "探討", "闡述"]
    for word in remove_words:
        if title_part.endswith(word):
            title_part = title_part[: -len(word)]

    title_part = re.sub(r"\s+", " ", title_part).strip()
    words = title_part.split()
    core_keywords = " ".join(words[:5]) if len(words) > 5 else title_part
    if len(core_keywords) > 20:
        core_keywords = core_keywords[:20]

    enhanced_query = f"{main_topic} {core_keywords}".strip()
    domain_keywords = {
        "技術": ["技術", "原理"],
        "發展": ["發展", "歷史"],
        "演進": ["演進", "過程"],
        "歷程": ["歷程", "階段"],
        "創新": ["創新", "突破"],
        "影響": ["影響", "作用"],
        "應用": ["應用", "使用"],
        "商業": ["商業", "市場"],
        "文化": ["文化", "現象"],
        "社會": ["社會", "效應"],
        "未來": ["未來", "趨勢"],
        "問題": ["問題", "挑戰"],
    }

    for keyword, additions in domain_keywords.items():
        if keyword in core_keywords:
            enhanced_query += f" {additions[0]}"
            break

    if len(enhanced_query) > 50:
        enhanced_query = enhanced_query[:50].strip()

    return enhanced_query


def is_duplicate_content(
    new_content: str,
    existing_content: str,
    check_length: int = DUPLICATE_CHECK_LENGTH,
    threshold: int = DUPLICATE_THRESHOLD,
) -> bool:
    new_clean = new_content.strip()[:check_length]
    if len(new_clean) < 20:
        return False
    recent_content = existing_content[-DUPLICATE_RECENT_WINDOW:]
    count = recent_content.count(new_clean)
    if count >= threshold:
        logger.warning(f"檢測到重複內容（出現 {count} 次）: {new_clean[:30]}...")
        return True
    return False


def is_content_sufficient(content: str, min_length: int = MIN_CONTEXT_LENGTH) -> bool:
    if not content or len(content.strip()) < min_length:
        return False

    insufficient_keywords = [
        "資料不足，無法針對此主題提供詳細說明",
        "資料不足，無法提供內容",
        "資料中沒有提到",
        "無法取得內容",
    ]
    for keyword in insufficient_keywords:
        if content.strip() == keyword or content.strip() == f"[{keyword}]":
            return False
    return True


def safe_retriever_invoke(retriever: Any, query: str):
    try:
        return retriever.invoke(query)
    except Exception as e:
        logger.error(f"檢索失敗（query={query[:50]}...）: {e}")
        return []


def print_section_header(title: str):
    logger.info("=" * 60)
    logger.info(f"  {title}")
    logger.info("=" * 60)


def normalize_markdown_headings(text: str, expected_level: str = "") -> str:
    lines = text.splitlines()
    fixed = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        fixed.append(line)
    return "\n".join(fixed).strip()


def save_report(
    topic: str, content: str, outline: list, success_items: int, total_items: int
) -> Optional[str]:
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = re.sub(r'[\\/:*?"<>|]', "_", topic).strip()
        output_filename = f"report_{safe_topic}_{timestamp}.txt"
        success_rate = (success_items / total_items * 100) if total_items > 0 else 0

        with open(output_filename, "w", encoding="utf-8") as f:
            f.write(f"主題：{topic}\n")
            f.write("=" * 60 + "\n")
            f.write(f"生成時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"成功率：{success_rate:.1f}% ({success_items}/{total_items})\n")
            f.write(f"總字數：{len(content)} 字元\n")
            f.write("=" * 60 + "\n\n")

            f.write("【報告大綱】\n\n")
            for section in outline:
                f.write(f"{section['title']}\n")
                for sub in section["subpoints"]:
                    if isinstance(sub, str):
                        f.write(f"  - {sub}\n")
                    elif isinstance(sub, dict):
                        f.write(f"  • {sub['title']}\n")
                        for sub_sub in sub["subpoints"]:
                            f.write(f"    - {sub_sub}\n")

            f.write("\n" + "=" * 60 + "\n\n")
            f.write("【報告內容】\n\n")
            f.write(content)

        logger.info(f"✅ 報告已成功儲存至 {output_filename}")
        return output_filename
    except Exception as e:
        logger.error(f"儲存檔案失敗: {e}")
        return None


# ========================================
# 內容生成函數 (MLX / CUDA 本機推論)
# ========================================

def generate_content_with_fallback(
    pipeline: RAGPipeline,
    retriever: Any,
    question: str,
    topic: str,
    llm: MLXChatModel,
    is_nested: bool = False,
    existing_content: str = "",
) -> Tuple[str, bool]:
    heading_level = "####" if is_nested else "###"
    max_tokens = CONTENT_LENGTH_NESTED if is_nested else CONTENT_LENGTH_NORMAL

    try:
        enhanced_query = enhance_search_query(question, topic)
        docs = safe_retriever_invoke(retriever, enhanced_query)

        if not docs:
            clean_question = (
                re.split("[：:]", question)[0].strip()
                if (":" in question or "：" in question)
                else question.strip()
            )
            docs = safe_retriever_invoke(retriever, clean_question)

        if not docs:
            docs = safe_retriever_invoke(retriever, topic)

        if not docs:
            return "[資料不足，無法提供內容]", False

        context_text = pipeline._docs_to_context(docs)
        if len(context_text) < MIN_CONTEXT_LENGTH:
            return "[資料不足，無法提供內容]", False

        cached_retriever = _CachedRetriever(docs)

        content_result = pipeline.run_content_generation(
            retriever=cached_retriever,
            question=question,
            llm_override=llm,
            heading_level=heading_level,
            max_tokens=max_tokens,
        )

        if not content_result:
            return "[生成失敗]", False

        lines = content_result.strip().split("\n")
        if lines:
            first_line = lines[0].strip()
            if first_line.startswith("#") or (len(first_line) < 50 and question in first_line):
                content_result = "\n".join(lines[1:]).strip()

        if not is_content_sufficient(content_result):
            if len(context_text) > FORCE_GENERATION_THRESHOLD:
                try:
                    content_result = pipeline.run_content_generation(
                        retriever=cached_retriever,
                        question=question,
                        llm_override=llm,
                        use_lenient_mode=True,
                        heading_level=heading_level,
                        max_tokens=max_tokens,
                    )
                    if not is_content_sufficient(content_result):
                        return "[資料不足，無法提供詳細說明]", False
                except Exception:
                    return "[資料不足，無法提供詳細說明]", False
            else:
                return "[資料不足，無法提供詳細說明]", False

        if existing_content and is_duplicate_content(content_result, existing_content):
            return "[內容重複，已省略]", False

        return content_result, True

    except Exception as e:
        logger.error(f"生成內容時發生錯誤: {e}")
        return f"[生成失敗: {e}]", False


# ========================================
# Markdown → 安全 HTML
# ========================================

_RE_BOLD = re.compile(r"\*\*(.+?)\*\*")
_RE_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")
_RE_CODE = re.compile(r"`([^`]+)`")
_RE_BULLET = re.compile(r"^\s*[-*•]\s+(.*)$")
_RE_ORDERED = re.compile(r"^\s*\d+[.)]\s+(.*)$")


def _inline_md(text: str) -> str:
    """先跳脫 HTML，再套用行內 Markdown（粗體 / 斜體 / 行內程式碼），確保不會注入標籤"""
    out = html.escape(text)
    out = _RE_CODE.sub(r"<code>\1</code>", out)
    out = _RE_BOLD.sub(r"<strong>\1</strong>", out)
    out = _RE_ITALIC.sub(r"<em>\1</em>", out)
    return out


def markdown_to_safe_html(text: str) -> str:
    """極簡 Markdown 轉換：段落 / 無序與有序清單 / 粗體 / 斜體 / 行內程式碼（輸入一律先跳脫）"""
    blocks: List[str] = []
    para: List[str] = []
    list_items: List[str] = []
    list_tag = ""

    def flush_para():
        if para:
            blocks.append("<p>" + "<br>".join(_inline_md(l) for l in para) + "</p>")
            para.clear()

    def flush_list():
        nonlocal list_tag
        if list_items:
            blocks.append(f"<{list_tag}>" + "".join(f"<li>{i}</li>" for i in list_items) + f"</{list_tag}>")
            list_items.clear()
        list_tag = ""

    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush_para()
            flush_list()
            continue
        mb, mo = _RE_BULLET.match(line), _RE_ORDERED.match(line)
        if mb or mo:
            flush_para()
            tag = "ul" if mb else "ol"
            if list_tag and list_tag != tag:
                flush_list()
            list_tag = tag
            list_items.append(_inline_md((mb or mo).group(1)))
        else:
            flush_list()
            para.append(line.strip())
    flush_para()
    flush_list()
    return "".join(blocks)


def _strip_md(text: str) -> str:
    """移除 Markdown 標記，供字數統計使用"""
    return re.sub(r"[*`_#]+", "", text or "")


def _render_item(question: str, content: str, success: bool, tag: str) -> str:
    body = markdown_to_safe_html(content) if success else f'<p class="item-failed">{html.escape(content)}</p>'
    return (
        f'<div class="result-card"><{tag}>{html.escape(question)}</{tag}>'
        f'<div class="result-content">{body}</div></div>\n'
    )


# ========================================
# 內容生成函數（循序執行：單一 GPU 無法真正並行，且循序才能讓重複偵測使用最新累積內容）
# ========================================

def _iter_outline_items(section: Dict) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for sub in section["subpoints"]:
        if isinstance(sub, str):
            items.append({"type": "standard", "question": sub})
        elif isinstance(sub, dict) and "title" in sub and "subpoints" in sub:
            for nested in sub["subpoints"]:
                items.append({"type": "nested", "question": nested, "group_title": sub["title"]})
    return items


def generate_content_concurrently(
    pipeline: RAGPipeline,
    retriever: Any,
    outline: List[Dict],
    topic: str,
    shared_llm: MLXChatModel,
    max_concurrency: int,
    progress_callback: Callable[[int, str, str], None],
    progress_lock: threading.Lock,
) -> Dict[str, Any]:
    """依大綱逐項生成內容。函式名稱與參數保留以相容既有呼叫；max_concurrency / progress_lock 已不再使用"""
    total_items = sum(len(_iter_outline_items(section)) for section in outline)

    processed = 0
    cumulative_content = ""
    markdown_parts: List[str] = []
    html_parts: List[str] = []
    failed_items = 0
    plain_chars = 0

    with shared_llm.hold():
        for section_idx, section in enumerate(outline, 1):
            section_title = section.get("title", f"章節 {section_idx}")
            html_parts.append(
                '<div class="report-section">'
                f'<h2 class="section-title"><span class="section-number">{section_idx}.</span> '
                f"{html.escape(section_title)}</h2>\n"
            )
            markdown_parts.append(f"## {section_idx}. {section_title}\n")

            current_group: Optional[str] = None
            for item in _iter_outline_items(section):
                question = item["question"]
                is_nested = item["type"] == "nested"
                try:
                    content, success = generate_content_with_fallback(
                        pipeline=pipeline,
                        retriever=retriever,
                        question=question,
                        topic=topic,
                        llm=shared_llm,
                        is_nested=is_nested,
                        existing_content=cumulative_content,
                    )
                    content = normalize_markdown_headings(content)
                except Exception as e:
                    logger.error(f"任務失敗: {e}")
                    content, success = "[生成服務失敗]", False

                if success:
                    cumulative_content += content + "\n"
                    plain_chars += len(_strip_md(content).replace("\n", ""))
                else:
                    failed_items += 1

                if is_nested:
                    group = item["group_title"]
                    if current_group != group:
                        if current_group is not None:
                            html_parts.append("</div>\n")
                        html_parts.append(
                            f'<div class="nested-section"><h3 class="nested-title">{html.escape(group)}</h3>\n'
                        )
                        markdown_parts.append(f"### {group}\n")
                        current_group = group
                    html_parts.append(f'<div class="nested-item">{_render_item(question, content, success, "h4")}</div>\n')
                    markdown_parts.append(f"#### {question}\n\n{content}\n")
                else:
                    if current_group is not None:
                        html_parts.append("</div>\n")
                        current_group = None
                    html_parts.append(f'<div class="subsection">{_render_item(question, content, success, "h3")}</div>\n')
                    markdown_parts.append(f"### {question}\n\n{content}\n")

                processed += 1
                try:
                    progress_callback(
                        processed,
                        "生成內容",
                        f"處理進度 {processed}/{total_items} 個小節：{question[:30]}...",
                    )
                except Exception:
                    pass

            if current_group is not None:
                html_parts.append("</div>\n")
            html_parts.append("</div>\n")

    return {
        "html_content": "".join(html_parts),
        "markdown_content": "\n".join(markdown_parts),
        "word_count": plain_chars,
        "processed_items": processed,
        "failed_items": failed_items,
        "total_items": total_items,
    }
