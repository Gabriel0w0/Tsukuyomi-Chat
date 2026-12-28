# -*- coding: utf-8 -*-
"""
結構化長期記憶管理系統 (Zero-LangChain 原生四階段架構)
- Storage: SQLite (memory_items 結構化主表) + ChromaDB (語意向量索引)
- Retrieval: Core 常駐畫像 + BGE/BM25 混合檢索 + 時效衰減與重要度複合排序
- Update: 候選萃取 -> 語意相似度比對 -> ADD / UPDATE / DELETE / NOOP 狀態機 -> 智慧淘汰
- Generation: 分層上下文注入（含相對時間標記）與短期對話滾動摘要
"""

import os
import re
import time
import math
import json
import uuid
import logging
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import jieba
import chromadb
from rank_bm25 import BM25Okapi

from config import DB_FILE, MAX_FACTS_PER_USER
from mlx_engine import get_shared_embedder
from utils.regex import extract_facts

logger = logging.getLogger("memory_manager")

MEMORY_VECTOR_DIR = os.path.join(os.getcwd(), "user_memory_vectors")

VALID_MEMORY_TYPES = {"core", "episodic", "preference"}

# 精準的第一人稱「自我揭露」線索（移除裸字「我」，避免「幫我查」「告訴我」等指令誤觸）
_SELF_DISCLOSURE_RE = re.compile(
    r"(?:我是|我叫|叫我|我的名字|我今年|我住在|我住|我來自|我讀|我在讀|我就讀|我在做|"
    r"我的工作|我的職業|我的專業|我的科系|我的專題|我的專案|我的目標|我的計畫|我的興趣|我的習慣|我的生日|"
    r"我平常|我每天|我通常|我喜歡|我超喜歡|我很喜歡|我愛吃|我愛喝|我超愛|我最愛|我偏愛|"
    r"我討厭|我不喜歡|我不吃|我不喝|我不加|我對.{1,10}過敏|"
    r"我養了|我有養|我最近在|我正在做|我正在準備|我準備考|我打算|我想學|我常用|"
    r"請記住|幫我記住|記住我|別忘了我)"
)

# 明顯的工具查詢／請求／發問句（若不含自我揭露，絕不送去記憶萃取）
_NON_PERSONAL_QUERY_RE = re.compile(
    r"(?:[？?]$|^(?:請問|幫我|麻煩|請直接|告訴我|跟我說|給我看|教我|查一下|搜尋|翻譯|總結|解釋|分析|寫一個|寫一段))",
    re.IGNORECASE,
)

# 僅當助理上一句真的是在詢問使用者個人背景／喜好時，才附帶上一句作為上下文
_BOT_PERSONAL_QUESTION_RE = re.compile(
    r"(?:你|主人)(?:平常|最|比較|最近|現在)*?(?:喜歡|愛吃|愛喝|討厭|住在|叫什麼|名字|在做什麼|興趣|習慣|目標|專題|工作|生日).*?[？?]"
)

_INVALID_MEMORY_RE = re.compile(
    r"([？?]$|(?:是什麼|是幾號|幾月幾號|是多少|是誰|在哪裡|如何|怎麼樣|怎麼辦|嗎|呢)[？?]?$|"
    r"^(?:請問|請直接|告訴我|跟我說|幫我|麻煩|查一下|搜尋|給我看)|\|\s*類型\s*=)",
    re.IGNORECASE,
)
# 攔截輕量 1B 模型照抄 Prompt 佔位符或範例字樣寫入記憶
_PLACEHOLDER_MEMORY_RE = re.compile(
    r"^(?:繁體中文短句|中文短句|完整(?:的)?繁體中文短句|使用者(?:的)?個人事實|個人事實|事實內容|簡短描述|記憶內容|內容|<[^>]+>|\.\.\.|無)$",
    re.IGNORECASE,
)
# 合法記憶至少要包含個人陳述／主謂關係，擋掉「中央氣象署」「AccuWeather」「台北天氣」這類純名詞碎片
_MEMORY_PREDICATE_RE = re.compile(
    r"(?:使用者|主人|喜歡|討厭|愛吃|愛喝|最愛|偏好|偏愛|不吃|不喝|不加|過敏|住在|來自|名字|叫|"
    r"就讀|科系|職業|工作|專題|專案|研究|目標|計畫|習慣|平常|每天|正在|準備|打算|想學|興趣|生日|養|常用|擅長|是)"
)
_RE_ENG_NUM = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]+")
_RE_SAFE_UID = re.compile(r"[^a-zA-Z0-9_-]")


def _is_bot_personal_question(last_bot_message: str) -> bool:
    text = (last_bot_message or "").strip()
    if not text or ("？" not in text and "?" not in text):
        return False
    return bool(_BOT_PERSONAL_QUESTION_RE.search(text))


def _should_extract_personal_memory(user_message: str, last_bot_message: str = "") -> bool:
    msg = (user_message or "").strip()
    if len(msg) < 4:
        return False
    if _SELF_DISCLOSURE_RE.search(msg):
        return True
    # 若助理上一句明確在詢問使用者的個人偏好／背景，且使用者給了非問句的簡短陳述回答，才允許萃取
    if _is_bot_personal_question(last_bot_message) and not _NON_PERSONAL_QUERY_RE.search(msg):
        return True
    return False


def _is_valid_memory_content(text: str, source_message: str = "") -> bool:
    clean = (text or "").strip()
    if len(clean) < 5 or len(clean) > 120:
        return False
    if _INVALID_MEMORY_RE.search(clean) or _PLACEHOLDER_MEMORY_RE.search(clean):
        return False
    if not _MEMORY_PREDICATE_RE.search(clean):
        return False
    # 防止 1B 小模型直接照抄 Prompt 的 Few-shot 範例文字（如「無糖拿鐵」）
    if source_message:
        for example_token in ("無糖拿鐵", "拿鐵", "研究所面試"):
            if example_token in clean and example_token not in source_message:
                return False
    return True


def _tokenize_zh_en(text: str) -> List[str]:
    tokens = _RE_ENG_NUM.findall(text.lower())
    for seg in _RE_CJK.findall(text):
        tokens.extend(t.strip() for t in jieba.cut(seg) if t.strip())
    return tokens if tokens else [text.lower()]


def _format_relative_time(ts: float, now: Optional[float] = None) -> str:
    now = now or time.time()
    delta_days = max(0.0, (now - ts) / 86400.0)
    if delta_days < 1.0:
        return "今天"
    if delta_days < 2.0:
        return "昨天"
    if delta_days < 7.0:
        return f"{int(delta_days)} 天前"
    if delta_days < 30.0:
        return f"{int(delta_days // 7)} 週前"
    return f"{int(delta_days // 30)} 個月前"


class MemorySystemManager:
    _instance: Optional["MemorySystemManager"] = None
    _lock = threading.Lock()

    def __init__(self, db_file: str = DB_FILE, embed_model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.db_file = db_file
        self.embed_model_name = embed_model_name
        self._embedder: Optional[Any] = None
        self._embed_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._chroma_lock = threading.Lock()
        self._clients: Dict[str, Any] = {}
        self._collections: Dict[str, chromadb.Collection] = {}
        self._migrated_users: Set[str] = set()
        self._token_cache: Dict[str, Tuple[str, List[str]]] = {}

        os.makedirs(MEMORY_VECTOR_DIR, exist_ok=True)
        self._init_schema()

    @classmethod
    def get_instance(cls) -> "MemorySystemManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _get_embedder(self) -> Any:
        """統一透過 mlx_engine.get_shared_embedder() 複用全程序唯一且執行緒安全的 BGE Embedding 單例"""
        with self._embed_lock:
            if self._embedder is None:
                self._embedder = get_shared_embedder(self.embed_model_name)
            return self._embedder

    @contextmanager
    def _get_conn(self):
        conn = sqlite3.connect(self.db_file, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._get_conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    memory_type TEXT DEFAULT 'episodic',
                    importance INTEGER DEFAULT 5,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_accessed REAL NOT NULL,
                    access_count INTEGER DEFAULT 1,
                    is_active INTEGER DEFAULT 1
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mem_user_active ON memory_items(user_id, is_active)"
            )

    def _get_collection(self, user_id: str) -> chromadb.Collection:
        safe_uid = _RE_SAFE_UID.sub("_", user_id)
        with self._chroma_lock:
            cached = self._collections.get(safe_uid)
            if cached is not None:
                return cached
            u_dir = os.path.join(MEMORY_VECTOR_DIR, safe_uid)
            os.makedirs(u_dir, exist_ok=True)
            client = self._clients.get(safe_uid)
            if client is None:
                client = chromadb.PersistentClient(path=u_dir)
                self._clients[safe_uid] = client
            col = client.get_or_create_collection(
                name="long_term_memories",
                metadata={"hnsw:space": "cosine"},
            )
            self._collections[safe_uid] = col
            return col

    def _upsert_vector(self, user_id: str, mem_id: str, content: str, mem_type: str, importance: int) -> None:
        try:
            embedder = self._get_embedder()
            vec = embedder.encode([content], normalize_embeddings=True).tolist()
            col = self._get_collection(user_id)
            col.upsert(
                ids=[mem_id],
                documents=[content],
                embeddings=vec,
                metadatas=[{"memory_type": mem_type, "importance": int(importance)}],
            )
        except Exception as e:
            logger.error(f"[MemorySys] 寫入 Chroma 向量失敗 ({mem_id}): {e}")

    def _delete_vector(self, user_id: str, mem_ids: List[str]) -> None:
        if not mem_ids:
            return
        try:
            col = self._get_collection(user_id)
            col.delete(ids=mem_ids)
        except Exception as e:
            logger.warning(f"[MemorySys] 移除 Chroma 向量失敗: {e}")

    # ==================== 舊版 user_memory.facts 自動遷移 ====================

    def ensure_migrated(self, user_id: str) -> None:
        """若舊表 user_memory 有 facts 且新表 memory_items 尚無紀錄，自動無痛遷移"""
        if user_id in self._migrated_users:
            return

        with self._db_lock:
            if user_id in self._migrated_users:
                return
            migrated: List[Tuple[str, str]] = []
            with self._get_conn() as conn:
                c = conn.cursor()
                c.execute("SELECT COUNT(1) AS cnt FROM memory_items WHERE user_id = ?", (user_id,))
                if c.fetchone()["cnt"] > 0:
                    self._migrated_users.add(user_id)
                    return

                try:
                    c.execute("SELECT facts FROM user_memory WHERE user_id = ?", (user_id,))
                    row = c.fetchone()
                except sqlite3.OperationalError:
                    self._migrated_users.add(user_id)
                    return

                if not row or not row["facts"]:
                    self._migrated_users.add(user_id)
                    return

                try:
                    old_facts = json.loads(row["facts"])
                except Exception:
                    self._migrated_users.add(user_id)
                    return

                if not isinstance(old_facts, list) or not old_facts:
                    self._migrated_users.add(user_id)
                    return

                now = time.time()
                for f in old_facts:
                    text = str(f).strip()
                    if not text:
                        continue
                    mid = str(uuid.uuid4())
                    c.execute(
                        """
                        INSERT INTO memory_items
                        (id, user_id, content, memory_type, importance, created_at, updated_at, last_accessed, access_count, is_active)
                        VALUES (?, ?, ?, 'core', 7, ?, ?, ?, 1, 1)
                        """,
                        (mid, user_id, text, now, now, now),
                    )
                    migrated.append((mid, text))

            self._migrated_users.add(user_id)

        if migrated:
            try:
                embedder = self._get_embedder()
                mids = [mid for mid, _ in migrated]
                texts = [text for _, text in migrated]
                vecs = embedder.encode(texts, normalize_embeddings=True).tolist()
                col = self._get_collection(user_id)
                col.upsert(
                    ids=mids,
                    documents=texts,
                    embeddings=vecs,
                    metadatas=[{"memory_type": "core", "importance": 7} for _ in migrated],
                )
            except Exception as e:
                logger.error(f"[MemorySys] 批次遷移 Chroma 向量失敗: {e}")
            logger.info(f"[MemorySys] 已將使用者 {user_id} 的 {len(migrated)} 條舊記憶遷移至 memory_items")

    # ==================== 1. Storage CRUD（供 UI 與內部共用） ====================

    def list_active_memories(self, user_id: str) -> List[Dict[str, Any]]:
        self.ensure_migrated(user_id)
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT id, content, memory_type, importance, created_at, updated_at, last_accessed, access_count
                FROM memory_items
                WHERE user_id = ? AND is_active = 1
                ORDER BY
                    CASE memory_type WHEN 'core' THEN 0 WHEN 'preference' THEN 1 ELSE 2 END,
                    importance DESC,
                    updated_at DESC
                """,
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_memory_item(
        self,
        user_id: str,
        content: str,
        memory_type: str = "core",
        importance: int = 8,
        max_facts: int = MAX_FACTS_PER_USER,
    ) -> Dict[str, Any]:
        self.ensure_migrated(user_id)
        clean = content.strip()
        mtype = memory_type if memory_type in VALID_MEMORY_TYPES else "episodic"
        imp = max(1, min(10, int(importance)))
        now = time.time()
        mem_id = str(uuid.uuid4())

        with self._db_lock:
            with self._get_conn() as conn:
                conn.execute(
                    """
                    INSERT INTO memory_items
                    (id, user_id, content, memory_type, importance, created_at, updated_at, last_accessed, access_count, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1)
                    """,
                    (mem_id, user_id, clean, mtype, imp, now, now, now),
                )

        self._upsert_vector(user_id, mem_id, clean, mtype, imp)
        self._evict_if_needed(user_id, max_facts)
        return {
            "id": mem_id,
            "content": clean,
            "memory_type": mtype,
            "importance": imp,
            "updated_at": now,
        }

    def update_memory_by_id(
        self,
        user_id: str,
        mem_id: str,
        new_content: str,
        memory_type: Optional[str] = None,
        importance: Optional[int] = None,
    ) -> bool:
        clean = new_content.strip()
        if not clean:
            return False
        now = time.time()

        with self._db_lock:
            with self._get_conn() as conn:
                row = conn.execute(
                    "SELECT memory_type, importance FROM memory_items WHERE id = ? AND user_id = ? AND is_active = 1",
                    (mem_id, user_id),
                ).fetchone()
                if not row:
                    return False

                final_type = memory_type if memory_type in VALID_MEMORY_TYPES else row["memory_type"]
                final_imp = max(1, min(10, int(importance))) if importance is not None else row["importance"]

                conn.execute(
                    """
                    UPDATE memory_items
                    SET content = ?, memory_type = ?, importance = ?, updated_at = ?, last_accessed = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (clean, final_type, final_imp, now, now, mem_id, user_id),
                )

        self._upsert_vector(user_id, mem_id, clean, final_type, final_imp)
        return True

    def soft_delete_memory_by_id(self, user_id: str, mem_id: str) -> bool:
        now = time.time()
        with self._db_lock:
            with self._get_conn() as conn:
                cur = conn.execute(
                    "UPDATE memory_items SET is_active = 0, updated_at = ? WHERE id = ? AND user_id = ? AND is_active = 1",
                    (now, mem_id, user_id),
                )
                affected = cur.rowcount
        self._token_cache.pop(mem_id, None)
        if affected > 0:
            self._delete_vector(user_id, [mem_id])
            return True
        return False

    def update_memory_by_index(self, user_id: str, index: int, new_content: str) -> Optional[List[Dict[str, Any]]]:
        items = self.list_active_memories(user_id)
        if index < 0 or index >= len(items):
            return None
        self.update_memory_by_id(user_id, items[index]["id"], new_content)
        return self.list_active_memories(user_id)

    def delete_memory_by_index(self, user_id: str, index: int) -> Optional[Tuple[List[Dict[str, Any]], str]]:
        items = self.list_active_memories(user_id)
        if index < 0 or index >= len(items):
            return None
        removed_text = items[index]["content"]
        self.soft_delete_memory_by_id(user_id, items[index]["id"])
        return self.list_active_memories(user_id), removed_text

    def clear_user_memories(self, user_id: str) -> None:
        with self._db_lock:
            with self._get_conn() as conn:
                rows = conn.execute(
                    "SELECT id FROM memory_items WHERE user_id = ?", (user_id,)
                ).fetchall()
                ids = [r["id"] for r in rows]
                conn.execute("DELETE FROM memory_items WHERE user_id = ?", (user_id,))
            self._migrated_users.discard(user_id)
        for mid in ids:
            self._token_cache.pop(mid, None)
        self._delete_vector(user_id, ids)

    def _get_tokens_cached(self, mem_id: str, content: str) -> List[str]:
        cached = self._token_cache.get(mem_id)
        if cached is not None and cached[0] == content:
            return cached[1]
        tokens = _tokenize_zh_en(content)
        if len(self._token_cache) >= 2000:
            self._token_cache.clear()
        self._token_cache[mem_id] = (content, tokens)
        return tokens

    def _evict_if_needed(self, user_id: str, max_facts: int) -> None:
        """淘汰重要度最低且最久未存取的非核心記憶"""
        items = self.list_active_memories(user_id)
        overflow = len(items) - max(1, int(max_facts))
        if overflow <= 0:
            return

        # 優先淘汰 episodic -> preference -> core，同類則依 importance 低、last_accessed 舊排序
        type_priority = {"episodic": 0, "preference": 1, "core": 2}
        victims = sorted(
            items,
            key=lambda m: (type_priority.get(m["memory_type"], 0), m["importance"], m["last_accessed"]),
        )[:overflow]

        for v in victims:
            self.soft_delete_memory_by_id(user_id, v["id"])
            logger.info(f"[MemorySys] 淘汰低活躍記憶: {v['content']} (type={v['memory_type']}, imp={v['importance']})")

    # ==================== 2. Retrieval（核心常駐 + 複合分數召回） ====================

    def retrieve_memories(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        core_limit: int = 6,
        is_recall_query: bool = False,
    ) -> Dict[str, List[Dict[str, Any]]]:
        all_active = self.list_active_memories(user_id)
        if not all_active:
            return {"core": [], "recalled": []}

        # A. 固定載入 Core Memory
        core_items = [
            m for m in all_active if m["memory_type"] == "core" or m["importance"] >= 8
        ][:core_limit]
        core_ids = {m["id"] for m in core_items}

        # B. 其餘記憶進行混合檢索 + 複合排序（若無文字查詢或無候選池則直接回傳 Core）
        pool = [m for m in all_active if m["id"] not in core_ids]
        clean_query = (query or "").strip()
        if not pool or not clean_query:
            return {"core": core_items, "recalled": []}

        effective_k = max(top_k, 12) if is_recall_query else top_k
        pool_map = {m["id"]: m for m in pool}

        # B1. 向量語意分數
        vec_sim: Dict[str, float] = {}
        try:
            embedder = self._get_embedder()
            q_vec = embedder.encode([clean_query], normalize_embeddings=True).tolist()
            col = self._get_collection(user_id)
            n_res = min(max(effective_k * 3, 15), len(all_active))
            res = col.query(query_embeddings=q_vec, n_results=n_res, include=["distances"])
            ids_res = (res.get("ids") or [[]])[0]
            dist_res = (res.get("distances") or [[]])[0]
            for mid, dist in zip(ids_res, dist_res):
                if mid in pool_map:
                    vec_sim[mid] = max(0.0, min(1.0, 1.0 - float(dist)))
        except Exception as e:
            logger.warning(f"[MemorySys] 向量召回降級: {e}")

        # B2. BM25 關鍵字分數（複用記憶斷詞快取）
        bm25_sim: Dict[str, float] = {}
        try:
            tokenized = [self._get_tokens_cached(m["id"], m["content"]) for m in pool]
            if any(tokenized):
                bm25 = BM25Okapi(tokenized)
                raw_scores = bm25.get_scores(_tokenize_zh_en(clean_query))
                max_s = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
                if max_s > 0:
                    for m, s in zip(pool, raw_scores):
                        bm25_sim[m["id"]] = float(s) / max_s
        except Exception:
            pass

        # B3. 複合分數：Rel(0.60) + Recency(0.20) + Importance(0.20)
        now = time.time()
        decay_lambda = 0.03
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for m in pool:
            mid = m["id"]
            rel = 0.70 * vec_sim.get(mid, 0.0) + 0.30 * bm25_sim.get(mid, 0.0)
            delta_days = max(0.0, (now - float(m["last_accessed"])) / 86400.0)
            recency = math.exp(-decay_lambda * delta_days)
            imp = float(m["importance"]) / 10.0

            # 非記憶回想問題時，過濾掉完全無關的低分條目
            if not is_recall_query and rel < 0.28:
                continue

            total_score = 0.60 * rel + 0.20 * recency + 0.20 * imp
            scored.append((total_score, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        recalled_items = [m for _, m in scored[:effective_k]]

        # 記憶強化：更新被召回記憶的存取時間與次數
        touched_ids = [m["id"] for m in recalled_items]
        if touched_ids:
            try:
                with self._db_lock:
                    with self._get_conn() as conn:
                        conn.executemany(
                            "UPDATE memory_items SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                            [(now, mid) for mid in touched_ids],
                        )
            except Exception:
                pass

        return {"core": core_items, "recalled": recalled_items}

    # ==================== 3. Update（萃取 + 語意衝突消解狀態機） ====================

    def _find_similar_memories(self, user_id: str, text: str, top_k: int = 3, threshold: float = 0.68) -> List[Dict[str, Any]]:
        active_map = {m["id"]: m for m in self.list_active_memories(user_id)}
        if not active_map:
            return []

        try:
            embedder = self._get_embedder()
            q_vec = embedder.encode([text], normalize_embeddings=True).tolist()
            col = self._get_collection(user_id)
            res = col.query(
                query_embeddings=q_vec,
                n_results=min(top_k, len(active_map)),
                include=["distances"],
            )
            ids_res = (res.get("ids") or [[]])[0]
            dist_res = (res.get("distances") or [[]])[0]

            matches: List[Dict[str, Any]] = []
            for mid, dist in zip(ids_res, dist_res):
                sim = 1.0 - float(dist)
                if mid in active_map and sim >= threshold:
                    item = dict(active_map[mid])
                    item["similarity"] = round(sim, 3)
                    matches.append(item)
            return matches
        except Exception as e:
            logger.warning(f"[MemorySys] 相似記憶查詢失敗: {e}")
            return []

    async def process_turn_memory(
        self,
        user_id: str,
        user_message: str,
        json_llm_caller: Callable[[str], Any],
        last_bot_message: str = "",
        max_facts: int = MAX_FACTS_PER_USER,
    ) -> None:
        """
        背景非同步執行：
        1. 從當輪對話萃取候選事實（附帶 type 與 importance）
        2. 檢索既有相似記憶並決策 ADD / UPDATE / DELETE / NOOP
        """
        msg = user_message.strip()
        if len(msg) < 3:
            return

        self.ensure_migrated(user_id)
        candidates: List[Dict[str, Any]] = []

        # 規則快速萃取（低延遲保底）
        regex_facts = extract_facts(msg)
        for rf in regex_facts:
            if isinstance(rf, str) and _is_valid_memory_content(rf, source_message=msg):
                candidates.append({"content": rf.strip(), "type": "core", "importance": 7})

        # 僅在命中精準「自我揭露」或回應助理的個人提問時，才呼叫輕量 memory_model 進行結構化萃取
        if not candidates and _should_extract_personal_memory(msg, last_bot_message):
            context_line = (
                f"上一句助理提問：「{last_bot_message[:100]}」\n"
                if _is_bot_personal_question(last_bot_message)
                else ""
            )
            extract_prompt = f"""你是嚴格的「個人長期記憶篩選器」。請只從「使用者訊息」中提取值得長期記住的使用者個人事實（姓名/稱呼、長期偏好、職業/科系、專案目標、生活習慣、飲食禁忌等）。

嚴格規則：
1. 只依據「使用者訊息」提取；絕不可提取查詢主題、天氣、新聞、網站名稱（如氣象署、網站名）、技術名詞或使用者下達的指令。
2. 每條 content 必須是以「使用者...」開頭的完整繁體中文陳述句，嚴禁輸出單純名詞碎片、問句或指令句。
3. type 只能是 "core"（背景/稱呼/目標）、"preference"（喜好/禁忌/工具偏好）或 "episodic"（近期進行中的個人任務）。
4. importance 為 1 到 10 的整數。
5. 若訊息只是查詢資訊、請求幫忙、閒聊打招呼或沒有明確個人事實，請務必回傳 {{"candidates": []}}。

範例 1：
使用者訊息：「我平常喜歡喝拿鐵，不加糖」
輸出：{{"candidates": [{{"content": "使用者平常喜歡喝無糖拿鐵", "type": "preference", "importance": 7}}]}}

範例 2：
使用者訊息：「請幫我查一下今天台北的天氣如何」
輸出：{{"candidates": []}}

範例 3：
使用者訊息：「請直接告訴我你查到的結果」
輸出：{{"candidates": []}}

現在請處理以下訊息，只輸出單一合法 JSON 物件：
{context_line}使用者訊息：「{msg}」"""
            extracted = await json_llm_caller(extract_prompt)
            raw_cands = (extracted or {}).get("candidates") or []
            seen_cands = set()
            for item in raw_cands:
                if len(candidates) >= 3:
                    break
                if isinstance(item, dict):
                    c_text = str(item.get("content") or "").strip()
                    norm_key = c_text.lower()
                    if norm_key in seen_cands:
                        continue
                    if _is_valid_memory_content(c_text, source_message=msg):
                        seen_cands.add(norm_key)
                        candidates.append(
                            {
                                "content": c_text,
                                "type": str(item.get("type") or "episodic").lower(),
                                "importance": int(item.get("importance") or 6),
                            }
                        )
                    else:
                        logger.info(f"[MemorySys][SKIP] 略過無效候選記憶: {c_text}")

        if not candidates:
            return

        # 逐條執行衝突消解狀態機
        for cand in candidates:
            c_text = cand["content"]
            c_type = cand["type"] if cand["type"] in VALID_MEMORY_TYPES else "episodic"
            c_imp = max(1, min(10, int(cand["importance"])))

            similar = self._find_similar_memories(user_id, c_text, top_k=3, threshold=0.68)

            # 無相似舊記憶 -> 直接 ADD
            if not similar:
                self.add_memory_item(user_id, c_text, memory_type=c_type, importance=c_imp, max_facts=max_facts)
                logger.info(f"[MemorySys][ADD] {c_text} ({c_type}, imp={c_imp})")
                continue

            # 完全相同 -> 直接 NOOP
            if any(m["content"].strip() == c_text for m in similar):
                logger.info(f"[MemorySys][NOOP-Exact] {c_text}")
                continue

            # 交由輕量模型判斷 ADD / UPDATE / DELETE / NOOP
            existing_lines = "\n".join(
                f'- id="{m["id"]}" | 內容="{m["content"]}" | 類型={m["memory_type"]}'
                for m in similar
            )
            reconcile_prompt = f"""你是記憶庫管理員。請比較「新事實」與「既有相似記憶」，決定單一更新動作：
- "NOOP"：意思完全重複，無需變更。
- "UPDATE"：新事實補充了細節或更新了舊記憶的狀態，請合併成一句更完整的新內容並填入 target_id。
- "DELETE"：新事實明確推翻或宣告某條舊記憶失效，請填入 target_id（若同時有新狀態可於 content 補充）。
- "ADD"：其實是不同面向的獨立資訊，應另存新條目。

既有相似記憶：
{existing_lines}

新事實：「{c_text}」

只輸出單一合法 JSON：
{{"action": "NOOP|UPDATE|DELETE|ADD", "target_id": "", "content": "{c_text}"}}"""

            decision = await json_llm_caller(reconcile_prompt)
            action = str((decision or {}).get("action") or "ADD").upper().strip()
            target_id = str((decision or {}).get("target_id") or "").strip()
            merged_content = str((decision or {}).get("content") or c_text).strip() or c_text
            if not _is_valid_memory_content(merged_content):
                merged_content = c_text

            valid_target_ids = {m["id"] for m in similar}

            if action == "NOOP":
                logger.info(f"[MemorySys][NOOP] 略過重複記憶: {c_text}")
            elif action == "UPDATE" and target_id in valid_target_ids:
                self.update_memory_by_id(user_id, target_id, merged_content, memory_type=c_type, importance=c_imp)
                logger.info(f"[MemorySys][UPDATE] ({target_id}) -> {merged_content}")
            elif action == "DELETE" and target_id in valid_target_ids:
                self.soft_delete_memory_by_id(user_id, target_id)
                logger.info(f"[MemorySys][DELETE] ({target_id})")
            else:
                self.add_memory_item(user_id, merged_content, memory_type=c_type, importance=c_imp, max_facts=max_facts)
                logger.info(f"[MemorySys][ADD] {merged_content}")

    # ==================== 4. Generation（分層上下文格式化） ====================

    @staticmethod
    def format_memories_for_prompt(retrieved: Dict[str, List[Dict[str, Any]]]) -> str:
        core_items = retrieved.get("core") or []
        recalled_items = retrieved.get("recalled") or []
        if not core_items and not recalled_items:
            return ""

        now = time.time()
        sections: List[str] = []

        if core_items:
            lines = "\n".join(f"- {m['content']}" for m in core_items)
            sections.append(f"[Core User Profile]\n{lines}")

        if recalled_items:
            lines = "\n".join(
                f"- [{_format_relative_time(float(m['updated_at']), now)}] {m['content']}"
                for m in recalled_items
            )
            sections.append(f"[Relevant Recalled Memories]\n{lines}")

        return (
            "\n\n".join(sections)
            + "\nNaturally weave these remembered facts into your responses when relevant, "
            "respecting the timeline, without explicitly stating that you read them from a database.\n"
        )