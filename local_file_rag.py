# -*- coding: utf-8 -*-
"""
端側混合檢索引擎 (Zero-LangChain — Hybrid Local RAG for Code & Papers)
支援：
1. PDF 論文「精確頁碼 (Page Number)」解析與段落優先滑動切塊
2. 原生 Hybrid Search：BM25Okapi (支援 C++ snake_case 識別符、英文術語與中文 jieba) + ChromaDB Dense Vector (BGE-Small) 透過 RRF 融合排序
"""

import os
import re
import hashlib
import logging
import threading
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional, FrozenSet

import jieba
import chromadb
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from mlx_engine import get_shared_embedder

logger = logging.getLogger("local_file_rag")

UPLOAD_DIR = os.path.join(os.getcwd(), "user_uploads")
VECTOR_DIR = os.path.join(os.getcwd(), "user_file_vectors")

CODE_EXTENSIONS = {".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hxx", ".py", ".js", ".ts", ".java", ".rs", ".go"}
TEXT_EXTENSIONS = {".md", ".txt", ".tex", ".json", ".yaml", ".yml", ".cmake"}

_RE_ENG_CODE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]+")
_RE_SAFE_UID = re.compile(r"[^a-zA-Z0-9_-]")
_RE_SAFE_FILENAME = re.compile(r'[\\/:*?"<>|]+')


@dataclass
class _NativeChunk:
    """輕量級原生文件切片結構"""
    page_content: str
    metadata: Dict[str, Any]


def _hybrid_code_and_text_tokenizer(text: str) -> List[str]:
    """
    專為 C++ 程式碼、arXiv 英文論文與繁體中文設計的混合分詞器：
    保留變數名稱 (如 bellman_ford, max_depth)、LaTeX 符號與英文單字，並對中文使用 jieba
    """
    tokens = _RE_ENG_CODE.findall(text.lower())
    for seg in _RE_CJK.findall(text):
        tokens.extend(tok.strip() for tok in jieba.cut(seg) if tok.strip())
    return tokens if tokens else [text.lower()]


def _split_text_native(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> List[str]:
    """純 Python 段落與句子優先滑動視窗切分器（取代 RecursiveCharacterTextSplitter）"""
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
            if len(para) <= chunk_size:
                current = para
            else:
                # 單一段落過長時，依句號/換行或滑動視窗切分
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(para), step):
                    sub = para[start : start + chunk_size].strip()
                    if sub:
                        chunks.append(sub)
                current = ""

    if current:
        chunks.append(current)

    return chunks


class LocalFileRAGManager:
    _instance = None
    _lock = threading.Lock()

    def __init__(self, embed_model_name: str = "BAAI/bge-small-zh-v1.5"):
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        os.makedirs(VECTOR_DIR, exist_ok=True)
        self.embedder = get_shared_embedder(embed_model_name)

        self._cache_lock = threading.Lock()
        self._clients: Dict[str, Any] = {}
        self._collections: Dict[str, chromadb.Collection] = {}
        # 快取每位使用者的文件切片與預斷詞結果: user_id -> [(cid, text, meta, tokens), ...]
        self._corpus_cache: Dict[str, List[Tuple[str, str, Dict[str, Any], List[str]]]] = {}
        # 快取對應 active_files 組合的 BM25Okapi: (user_id, frozenset|None) -> (filtered_items, id_to_item, bm25)
        self._bm25_cache: Dict[
            Tuple[str, Optional[FrozenSet[str]]],
            Tuple[List[Tuple[str, str, Dict[str, Any]]], Dict[str, Tuple[str, Dict[str, Any]]], Optional[BM25Okapi]],
        ] = {}

    @classmethod
    def get_instance(cls) -> "LocalFileRAGManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _get_user_paths(self, user_id: str) -> Tuple[str, str]:
        safe_uid = _RE_SAFE_UID.sub("_", user_id)
        u_upload = os.path.join(UPLOAD_DIR, safe_uid)
        u_vector = os.path.join(VECTOR_DIR, safe_uid)
        os.makedirs(u_upload, exist_ok=True)
        os.makedirs(u_vector, exist_ok=True)
        return u_upload, u_vector

    @staticmethod
    def _safe_upload_path(u_upload: str, filename: str) -> Tuple[str, str]:
        """淨化檔名並驗證最終路徑絕不逸出使用者上傳目錄（防止 Path Traversal）"""
        safe_name = _RE_SAFE_FILENAME.sub("__", filename or "").lstrip("._")
        safe_name = safe_name.replace("..", "__")
        if not safe_name:
            safe_name = f"file_{hashlib.md5((filename or '').encode('utf-8')).hexdigest()[:8]}"
        base_real = os.path.realpath(u_upload)
        target_path = os.path.realpath(os.path.join(base_real, safe_name))
        if not (target_path == base_real or target_path.startswith(base_real + os.sep)):
            raise ValueError(f"非法的檔案路徑: {filename}")
        return safe_name, target_path

    def _get_collection(self, u_vector: str) -> chromadb.Collection:
        """取得或建立快取的原生 ChromaDB Collection（相容舊版 LangChain 的 'langchain' Collection）"""
        with self._cache_lock:
            cached = self._collections.get(u_vector)
            if cached is not None:
                return cached

            client = self._clients.get(u_vector)
            if client is None:
                client = chromadb.PersistentClient(path=u_vector)
                self._clients[u_vector] = client

            existing_cols = [c.name for c in client.list_collections()]
            if "langchain" in existing_cols:
                col = client.get_collection(name="langchain")
            else:
                col = client.get_or_create_collection(
                    name="local_files",
                    metadata={"hnsw:space": "cosine"},
                )
            self._collections[u_vector] = col
            return col

    def _invalidate_user_cache(self, user_id: str) -> None:
        """當使用者新增或刪除檔案時清除對應的語料與 BM25 快取"""
        with self._cache_lock:
            self._corpus_cache.pop(user_id, None)
            stale_keys = [k for k in self._bm25_cache if k[0] == user_id]
            for k in stale_keys:
                self._bm25_cache.pop(k, None)

    def _load_user_corpus(
        self, user_id: str, collection: chromadb.Collection
    ) -> List[Tuple[str, str, Dict[str, Any], List[str]]]:
        """取得（或建立並快取）使用者的文件與預先斷詞結果，避免每輪對話重跑 Jieba"""
        with self._cache_lock:
            cached = self._corpus_cache.get(user_id)
            if cached is not None:
                return cached

        db_data = collection.get(include=["documents", "metadatas"])
        raw_ids = db_data.get("ids") or []
        raw_docs = db_data.get("documents") or []
        raw_metas = db_data.get("metadatas") or []

        corpus: List[Tuple[str, str, Dict[str, Any], List[str]]] = []
        for cid, text, meta in zip(raw_ids, raw_docs, raw_metas):
            doc_text = text or ""
            corpus.append((cid, doc_text, meta or {}, _hybrid_code_and_text_tokenizer(doc_text)))

        with self._cache_lock:
            self._corpus_cache[user_id] = corpus
        return corpus

    # ==================== 檔案解析與行號/頁碼切塊 ====================

    def _chunk_code_with_line_numbers(
        self, content: str, filename: str, lines_per_chunk: int = 45, overlap_lines: int = 10
    ) -> List[_NativeChunk]:
        """將 C++ / Python 程式碼按行號切塊，並在內容開頭標註精確行號區間"""
        lines = content.splitlines()
        total_lines = len(lines)
        chunks: List[_NativeChunk] = []

        if total_lines == 0:
            return chunks

        step = max(1, lines_per_chunk - overlap_lines)
        for start_idx in range(0, total_lines, step):
            end_idx = min(total_lines, start_idx + lines_per_chunk)
            start_line = start_idx + 1
            end_line = end_idx

            numbered_lines = [
                f"{line_no:4d} | {lines[line_no - 1]}"
                for line_no in range(start_line, end_line + 1)
            ]
            chunk_body = "\n".join(numbered_lines)
            header = f"【檔案：{filename} | 行號：Lines {start_line}-{end_line}】\n"

            chunks.append(
                _NativeChunk(
                    page_content=header + chunk_body,
                    metadata={
                        "source": filename,
                        "location": f"Lines {start_line}-{end_line}",
                        "type": "code",
                    },
                )
            )
            if end_idx >= total_lines:
                break
        return chunks

    def _chunk_pdf_with_pages(self, file_path: str, filename: str) -> List[_NativeChunk]:
        """解析 PDF 論文，保留頁碼與 LaTeX 數學公式上下文"""
        chunks: List[_NativeChunk] = []
        try:
            reader = PdfReader(file_path)
            for page_idx, page in enumerate(reader.pages):
                page_num = page_idx + 1
                raw_text = page.extract_text() or ""
                if not raw_text.strip():
                    continue
                sub_chunks = _split_text_native(raw_text, chunk_size=900, chunk_overlap=150)
                for sub_idx, chunk in enumerate(sub_chunks, 1):
                    header = f"【論文檔案：{filename} | 頁碼：Page {page_num} (Part {sub_idx})】\n"
                    chunks.append(
                        _NativeChunk(
                            page_content=header + chunk,
                            metadata={
                                "source": filename,
                                "location": f"Page {page_num}",
                                "type": "pdf",
                            },
                        )
                    )
        except Exception as e:
            logger.error(f"[LocalRAG] 解析 PDF 失敗 ({filename}): {e}")
        return chunks

    def _chunk_plain_text(self, content: str, filename: str) -> List[_NativeChunk]:
        """解析 Markdown / LaTeX (.tex) / 一般文字檔，保留行號區間"""
        return self._chunk_code_with_line_numbers(content, filename, lines_per_chunk=50, overlap_lines=10)

    # ==================== 索引建立與管理 ====================

    def ingest_file(self, user_id: str, filename: str, file_bytes: bytes) -> Dict[str, Any]:
        """儲存上傳的檔案並建立原生端側向量索引"""
        u_upload, u_vector = self._get_user_paths(user_id)
        try:
            safe_name, file_path = self._safe_upload_path(u_upload, filename)
        except ValueError as e:
            return {"success": False, "error": str(e)}

        with open(file_path, "wb") as f:
            f.write(file_bytes)

        ext = os.path.splitext(safe_name)[1].lower()
        chunks: List[_NativeChunk] = []

        if ext == ".pdf":
            chunks = self._chunk_pdf_with_pages(file_path, filename)
        elif ext in CODE_EXTENSIONS or ext in TEXT_EXTENSIONS:
            text_content = file_bytes.decode("utf-8", errors="replace")
            if ext in CODE_EXTENSIONS:
                chunks = self._chunk_code_with_line_numbers(text_content, filename)
            else:
                chunks = self._chunk_plain_text(text_content, filename)
        else:
            try:
                text_content = file_bytes.decode("utf-8")
                chunks = self._chunk_code_with_line_numbers(text_content, filename)
            except UnicodeDecodeError:
                os.remove(file_path)
                return {"success": False, "error": f"不支援的二進位檔案格式: {filename}"}

        if not chunks:
            return {"success": False, "error": f"無法從檔案提取有效內容: {filename}"}

        collection = self._get_collection(u_vector)
        try:
            existing = collection.get(where={"source": filename}, include=[])
            if existing and existing.get("ids"):
                collection.delete(ids=existing["ids"])
        except Exception:
            pass

        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]
        ids = [
            hashlib.md5(f"{filename}_{i}_{c.page_content[:30]}".encode("utf-8")).hexdigest() + f"_{i}"
            for i, c in enumerate(chunks)
        ]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()

        collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        self._invalidate_user_cache(user_id)
        logger.info(f"[LocalRAG] 已為使用者 {user_id} 索引 {filename} (共 {len(chunks)} 個 Chunks)")

        return {
            "success": True,
            "filename": filename,
            "size": len(file_bytes),
            "chunks": len(chunks),
        }

    def list_files(self, user_id: str) -> List[Dict[str, Any]]:
        """列出使用者目前已索引的檔案清單"""
        with self._cache_lock:
            cached = self._corpus_cache.get(user_id)
        if cached is not None:
            file_stats: Dict[str, int] = {}
            for _, _, meta, _ in cached:
                src = meta.get("source")
                if src:
                    file_stats[src] = file_stats.get(src, 0) + 1
            return [{"name": k, "chunks": v} for k, v in file_stats.items()]

        _, u_vector = self._get_user_paths(user_id)
        sqlite_path = os.path.join(u_vector, "chroma.sqlite3")
        if not os.path.exists(sqlite_path):
            return []

        try:
            collection = self._get_collection(u_vector)
            metadatas = collection.get(include=["metadatas"]).get("metadatas") or []
            file_stats = {}
            for meta in metadatas:
                if meta and "source" in meta:
                    src = meta["source"]
                    file_stats[src] = file_stats.get(src, 0) + 1
            return [{"name": k, "chunks": v} for k, v in file_stats.items()]
        except Exception as e:
            logger.error(f"[LocalRAG] 讀取檔案列表失敗: {e}")
            return []

    def delete_file(self, user_id: str, filename: str) -> bool:
        """從向量庫與硬碟刪除指定檔案"""
        u_upload, u_vector = self._get_user_paths(user_id)
        try:
            _, file_path = self._safe_upload_path(u_upload, filename)
            if os.path.exists(file_path):
                os.remove(file_path)
        except ValueError:
            pass

        try:
            collection = self._get_collection(u_vector)
            existing = collection.get(where={"source": filename}, include=[])
            if existing and existing.get("ids"):
                collection.delete(ids=existing["ids"])
            self._invalidate_user_cache(user_id)
            return True
        except Exception as e:
            logger.error(f"[LocalRAG] 刪除檔案失敗 ({filename}): {e}")
            return False

    # ==================== 原生端側混合檢索 (BM25Okapi + Chroma Vector + RRF) ====================

    def retrieve_hybrid(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        active_files: Optional[List[str]] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        執行原生 Hybrid Search (BM25 權重 0.45 + BGE 稠密向量權重 0.55)
        同時精準命中 C++ 函數名/LaTeX 變數 (BM25) 與語意概念 (Vector)
        """
        if not query or not query.strip():
            return "", []
        if active_files is not None and len(active_files) == 0:
            return "", []

        _, u_vector = self._get_user_paths(user_id)
        sqlite_path = os.path.join(u_vector, "chroma.sqlite3")
        if not os.path.exists(sqlite_path):
            return "", []

        try:
            collection = self._get_collection(u_vector)
            active_set: Optional[FrozenSet[str]] = (
                frozenset(active_files) if active_files is not None else None
            )
            cache_key = (user_id, active_set)

            with self._cache_lock:
                bm25_entry = self._bm25_cache.get(cache_key)

            if bm25_entry is None:
                corpus = self._load_user_corpus(user_id, collection)
                if not corpus:
                    return "", []

                filtered_items: List[Tuple[str, str, Dict[str, Any]]] = []
                id_to_item: Dict[str, Tuple[str, Dict[str, Any]]] = {}
                tokenized_corpus: List[List[str]] = []

                for cid, text, meta, tokens in corpus:
                    if active_set is not None and meta.get("source") not in active_set:
                        continue
                    filtered_items.append((cid, text, meta))
                    id_to_item[cid] = (text, meta)
                    tokenized_corpus.append(tokens)

                if not filtered_items:
                    return "", []

                bm25 = BM25Okapi(tokenized_corpus) if any(tokenized_corpus) else None
                bm25_entry = (filtered_items, id_to_item, bm25)
                with self._cache_lock:
                    # 防止單一使用者切換大量不同勾選組合造成快取膨脹
                    if len(self._bm25_cache) >= 32:
                        self._bm25_cache.clear()
                    self._bm25_cache[cache_key] = bm25_entry

            filtered_items, id_to_item, bm25 = bm25_entry
            if not filtered_items:
                return "", []

            k = min(top_k, len(filtered_items))
            rrf_k = 60
            bm25_weight = 0.45
            vector_weight = 0.55
            rrf_scores: Dict[str, float] = {}

            # 1. ChromaDB 語意向量檢索
            query_vec = self.embedder.encode([query], normalize_embeddings=True).tolist()
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": query_vec,
                "n_results": k,
            }
            if active_files:
                query_kwargs["where"] = (
                    {"source": active_files[0]}
                    if len(active_files) == 1
                    else {"source": {"$in": active_files}}
                )

            vec_res = collection.query(**query_kwargs)
            vec_ids = (vec_res.get("ids") or [[]])[0]
            for rank, cid in enumerate(vec_ids):
                if cid in id_to_item:
                    rrf_scores[cid] = rrf_scores.get(cid, 0.0) + vector_weight / (rrf_k + rank + 1)

            # 2. BM25Okapi 關鍵字檢索（複用快取索引，無需每輪重跑 Jieba 斷詞）
            if bm25 is not None:
                query_tokens = _hybrid_code_and_text_tokenizer(query)
                bm25_scores = bm25.get_scores(query_tokens)

                ranked_indices = sorted(
                    range(len(bm25_scores)),
                    key=lambda idx: bm25_scores[idx],
                    reverse=True,
                )[:k]

                for rank, idx in enumerate(ranked_indices):
                    if bm25_scores[idx] > 0:
                        cid = filtered_items[idx][0]
                        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + bm25_weight / (rrf_k + rank + 1)

            # 3. 依 RRF 融合總分排序並組裝回傳內容
            ranked_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

            context_blocks: List[str] = []
            sources: List[Dict[str, Any]] = []
            source_by_key: Dict[str, Dict[str, Any]] = {}
            header_strip_re = re.compile(r"^【[^】]+】\s*\n?")

            for cid in ranked_cids:
                text, meta = id_to_item[cid]
                src = meta.get("source", "未知檔案")
                loc = meta.get("location", "")
                doc_type = meta.get("type", "text")
                score = round(float(rrf_scores.get(cid, 0.0)), 4)
                context_blocks.append(text)

                clean_excerpt = header_strip_re.sub("", text, count=1).strip()
                excerpt_trimmed = clean_excerpt[:2500]
                badge_key = f"{src} ({loc})" if loc else src

                if badge_key not in source_by_key:
                    entry: Dict[str, Any] = {
                        "title": badge_key,
                        "url": "",
                        "kind": "rag",
                        "filename": src,
                        "location": loc,
                        "doc_type": doc_type,
                        "score": score,
                        "snippet": excerpt_trimmed,
                        "chunks": [excerpt_trimmed] if excerpt_trimmed else [],
                        "query": query[:200],
                    }
                    source_by_key[badge_key] = entry
                    sources.append(entry)
                else:
                    existing = source_by_key[badge_key]
                    if excerpt_trimmed and excerpt_trimmed not in existing["chunks"]:
                        existing["chunks"].append(excerpt_trimmed)
                        existing["snippet"] = "\n\n---\n\n".join(existing["chunks"])[:4500]
                    if score > float(existing.get("score", 0.0)):
                        existing["score"] = score

            return "\n\n" + ("\n" + "=" * 40 + "\n").join(context_blocks), sources

        except Exception as e:
            logger.error(f"[LocalRAG] 混合檢索失敗: {e}")
            return "", []