# -*- coding: utf-8 -*-
"""
跨平台本機模型推論引擎 (macOS MLX / Windows & Linux CUDA 雙引擎自動切換)
支援純文字與多模態視覺推論 (Gemma 3 4B+ / Gemma 4)，維持單一常駐 GPU 執行緒與即時逐字串流
"""

import base64
import gc
import inspect
import io
import json
import logging
import os
import platform
import queue
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from PIL import Image, ImageOps

import config

logger = logging.getLogger("mlx_engine")

MEMORY_MODEL_ID = getattr(config, "MEMORY_MODEL_ID", "mlx-community/gemma-3-1b-it-4bit")

STOP_STRINGS = ("<end_of_turn>", "<turn|>", "<eos>", "<|eot_id|>", "<|im_end|>", "</s>")

# 視覺能力名稱規則（1B 明確排除，4B+ / Gemma 4 / 常見 VLM 納入）
_TEXT_ONLY_PATTERN = re.compile(r"gemma[-_]?3[-_]?1b", re.IGNORECASE)
_VISION_NAME_PATTERN = re.compile(
    r"(gemma[-_]?3[-_]?(4b|12b|27b)|gemma[-_]?3n|gemma[-_]?4|ministral[-_]?3|"
    r"qwen[\d.]*[-_]?vl|llama[-_]?3\.2[-_]?(11b|90b)[-_]?vision|"
    r"llava|pixtral|paligemma|minicpm[-_]?v|internvl|smolvlm|moondream|[-_]vl\b|vision)",
    re.IGNORECASE,
)
_VISION_CONFIG_KEYS = ("vision_config", "visual", "vision_tower", "mm_vision_tower")

# ==================== 1. 自動偵測硬體與推論後端 ====================
IS_APPLE_SILICON = (sys.platform == "darwin" and platform.machine() == "arm64")
BACKEND = "none"
HAS_MLX_VLM = False
HAS_TORCH_VLM = False
_VLM_TPL_ACCEPTS_THINKING = False
_VLM_GEN_ACCEPTS_SKIP_SPECIAL = False
_StopEventCriteria: Optional[Any] = None
StoppingCriteriaList: Optional[Any] = None

if IS_APPLE_SILICON:
    try:
        import mlx.core as mx
        from mlx_lm import (
            load as mlx_load,
            generate as mlx_generate,
            stream_generate as mlx_stream_generate,
        )
        from mlx_lm.sample_utils import make_sampler

        BACKEND = "mlx"
        logger.info("🍎 偵測到 Apple Silicon，啟用 MLX Metal 推論引擎")

        try:
            from mlx_vlm import load as vlm_load
            from mlx_vlm.generate import stream_generate as vlm_stream_generate
            from mlx_vlm.prompt_utils import apply_chat_template as vlm_apply_chat_template
            from mlx_vlm.utils import load_config as vlm_load_config

            HAS_MLX_VLM = True
            try:
                _tpl_params = inspect.signature(vlm_apply_chat_template).parameters
                _VLM_TPL_ACCEPTS_THINKING = "enable_thinking" in _tpl_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in _tpl_params.values()
                )
            except (TypeError, ValueError):
                _VLM_TPL_ACCEPTS_THINKING = False

            try:
                _gen_params = inspect.signature(vlm_stream_generate).parameters
                _VLM_GEN_ACCEPTS_SKIP_SPECIAL = "skip_special_tokens" in _gen_params
            except (TypeError, ValueError):
                _VLM_GEN_ACCEPTS_SKIP_SPECIAL = False

            logger.info("👁️ 已偵測到 mlx-vlm，支援 Gemma 3 / Gemma 4 多模態視覺推論")
        except ImportError:
            logger.warning("⚠️ 未安裝 mlx-vlm，視覺辨識功能暫時停用（請執行 `uv pip install mlx-vlm`）")
    except ImportError:
        logger.warning("未安裝 mlx-lm，嘗試切換至 PyTorch 後端...")

if BACKEND == "none":
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            StoppingCriteria,
            StoppingCriteriaList as _HFStoppingCriteriaList,
            TextIteratorStreamer,
        )

        StoppingCriteriaList = _HFStoppingCriteriaList

        class _TorchStopEventCriteria(StoppingCriteria):
            """在每個生成步檢查 stop_event，確保前端按下停止或命中結束標記時立即釋放 CUDA"""

            def __init__(self, stop_event: threading.Event):
                super().__init__()
                self._stop_event = stop_event

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return self._stop_event.is_set()

        _StopEventCriteria = _TorchStopEventCriteria

        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            HAS_TORCH_VLM = True
        except ImportError:
            AutoModelForImageTextToText = None
            AutoProcessor = None

        BACKEND = "torch"
        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        logger.info(f"🐧🪟 啟用 PyTorch Transformers 推論引擎 (硬體: {device_name})")
    except ImportError as e:
        raise RuntimeError(
            "找不到可用的推論引擎！macOS 請安裝 `mlx-lm`，"
            "Windows/Linux 請安裝 `torch transformers accelerate bitsandbytes`。"
        ) from e


# ==================== 2. MLX 模型名稱自動轉譯與能力檢測 ====================
MLX_TO_HF_MAP = {
    "mlx-community/gemma-3-1b-it-4bit": "unsloth/gemma-3-1b-it-bnb-4bit",
    "mlx-community/gemma-3-4b-it-8bit": "unsloth/gemma-3-4b-it-bnb-4bit",
    "mlx-community/gemma-3-4b-it-4bit": "unsloth/gemma-3-4b-it-bnb-4bit",
    "mlx-community/gemma-3-12b-it-4bit": "unsloth/gemma-3-12b-it-bnb-4bit",
    "mlx-community/gemma-4-e2b-it-4bit": "google/gemma-4-E2B-it",
    "mlx-community/gemma-4-e4b-it-4bit": "google/gemma-4-E4B-it",
    "mlx-community/gemma-4-12B-it-4bit": "google/gemma-4-12B-it",
    "mlx-community/Ministral-3-3B-Instruct-2512-4bit": "mistralai/Ministral-3-3B-Instruct-2512",
    "mlx-community/Ministral-3-3B-Reasoning-2512-4bit": "mistralai/Ministral-3-3B-Reasoning-2512",
    "mlx-community/Phi-4-mini-instruct-4bit": "microsoft/Phi-4-mini-instruct",
}


def resolve_model_id_for_backend(model_id: str) -> str:
    """若在 Windows/Linux (CUDA) 收到 mlx-community 專用權重名稱，自動轉為標準 HuggingFace 權重"""
    if BACKEND == "mlx":
        return model_id
    if model_id in MLX_TO_HF_MAP:
        mapped = MLX_TO_HF_MAP[model_id]
        logger.info(f"🔄 [CUDA 相容映射] 將 MLX 模型 '{model_id}' 自動映射為 '{mapped}'")
        return mapped
    return model_id


def _backend_supports_vlm() -> bool:
    return (BACKEND == "mlx" and HAS_MLX_VLM) or (BACKEND == "torch" and HAS_TORCH_VLM)


def _detect_multimodal_config(model_id: str) -> Optional[bool]:
    """僅讀取本地路徑或 HuggingFace 本機快取的 config.json，避免阻塞網路"""
    try:
        local_cfg = Path(model_id) / "config.json"
        if not local_cfg.is_file():
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(
                repo_id=model_id,
                filename="config.json",
                local_files_only=True,
            )
            local_cfg = Path(cfg_path)
        cfg = json.loads(local_cfg.read_text(encoding="utf-8"))
        if isinstance(cfg, dict):
            return any(k in cfg for k in _VISION_CONFIG_KEYS)
    except Exception:
        return None
    return None


def _is_multimodal_model_id(model_id: str) -> bool:
    """判斷指定模型是否為多模態視覺架構"""
    if not model_id:
        return False
    if _TEXT_ONLY_PATTERN.search(model_id):
        return False

    cfg_result = _detect_multimodal_config(model_id)
    if cfg_result is not None:
        return cfg_result

    return bool(_VISION_NAME_PATTERN.search(model_id))


def check_model_supports_vision(model_id: Optional[str]) -> bool:
    """供後端 API 與前端動態查詢：目前指定模型在當前環境是否支援圖片辨識"""
    if not model_id or not _backend_supports_vlm():
        return False

    # 1. 若為當前已載入的主模型，直接回傳真實狀態
    if (
        _shared_llm_instance is not None
        and _shared_llm_instance.model_name_or_path == model_id
    ):
        return _shared_llm_instance.supports_vision

    # 2. 否則以本地 config.json 或命名規則判定
    resolved = resolve_model_id_for_backend(model_id)
    return _is_multimodal_model_id(resolved)


_THINKING_MODEL_PAT = re.compile(
    r"(gemma[-_]?4|qwen[-_]?3|deepseek[-_]?r1|\bqwq\b|thinking|reasoning)",
    re.IGNORECASE,
)
_THINKING_TEMPLATE_PAT = re.compile(
    r"(enable_thinking|<think>|</think>|<\|thought\|>|channel>thought|start_thought|end_thought)",
    re.IGNORECASE,
)
_THINKING_CONFIG_CACHE: Dict[str, Optional[bool]] = {}


def _read_local_hub_text(model_id: str, filename: str) -> Optional[str]:
    """僅從本地路徑或 HuggingFace 本機快取讀取檔案內容（不聯網）"""
    try:
        local_file = Path(model_id) / filename
        if not local_file.is_file():
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(
                repo_id=model_id,
                filename=filename,
                local_files_only=True,
            )
            local_file = Path(cached)
        return local_file.read_text(encoding="utf-8")
    except Exception:
        return None


def _detect_thinking_config(model_id: str) -> Optional[bool]:
    """
    優先檢查本機快取的 chat_template.jinja 或 tokenizer_config.json 的 chat_template：
    - 找到非空 template 時，回傳是否含 enable_thinking / <think> / thought 等思考標記
    - 尚未下載或找不到 template 時，回傳 None 交由命名規則回退
    """
    if model_id in _THINKING_CONFIG_CACHE:
        return _THINKING_CONFIG_CACHE[model_id]

    templates: List[str] = []

    jinja_text = _read_local_hub_text(model_id, "chat_template.jinja")
    if jinja_text and jinja_text.strip():
        templates.append(jinja_text)

    tok_cfg_raw = _read_local_hub_text(model_id, "tokenizer_config.json")
    if tok_cfg_raw:
        try:
            tok_cfg = json.loads(tok_cfg_raw)
            if isinstance(tok_cfg, dict):
                ct = tok_cfg.get("chat_template")
                if isinstance(ct, str) and ct.strip():
                    templates.append(ct)
                elif isinstance(ct, list):
                    for item in ct:
                        if isinstance(item, dict) and isinstance(item.get("template"), str):
                            templates.append(item["template"])
        except Exception:
            pass

    if not templates:
        return None

    combined = "\n".join(templates)
    result = bool(_THINKING_TEMPLATE_PAT.search(combined))
    _THINKING_CONFIG_CACHE[model_id] = result
    return result


def check_model_supports_thinking(model_id: Optional[str]) -> bool:
    """判定指定模型是否支援 Thinking / CoT 切換模式（優先讀取本機 tokenizer_config.json，缺檔回退命名規則）"""
    if not model_id:
        return False

    clean_id = str(model_id).strip()
    resolved = resolve_model_id_for_backend(clean_id)

    for candidate in dict.fromkeys((resolved, clean_id)):
        cfg_result = _detect_thinking_config(candidate)
        if cfg_result is not None:
            return cfg_result

    return bool(_THINKING_MODEL_PAT.search(f"{clean_id} {resolved}"))


def decode_base64_images(
    images_b64: Optional[List[str]], max_side: int = 1024
) -> List[Image.Image]:
    """將前端傳來的 Base64 Data URL 轉為正規化的 PIL RGB Image 清單"""
    if not images_b64:
        return []

    pil_images: List[Image.Image] = []
    for item in images_b64[:4]:  # 單輪上限 4 張防止顯存暴增
        if not item or not isinstance(item, str):
            continue
        try:
            raw_b64 = item.split(",", 1)[1] if "," in item else item
            raw_bytes = base64.b64decode(raw_b64)
            img = Image.open(io.BytesIO(raw_bytes))
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            pil_images.append(img)
        except Exception as e:
            logger.warning(f"略過無效圖片資料: {e}")
    return pil_images


_STOP_PREFIXES = frozenset(
    s[:k] for s in STOP_STRINGS for k in range(1, len(s))
)
_MAX_STOP_PREFIX_LEN = max((len(p) for p in _STOP_PREFIXES), default=0)


class _SlidingTokenDecoder:
    """
    O(1) 滑動視窗增量 Token 解碼器（專為 mlx-vlm 多位元組中文 / Emoji 與 SentencePiece 前導空白設計）
    將視窗長度嚴格限制在 max_window 內，避免原本每步對全量 generated_token_ids 重解造成的 O(N^2) 掉速。
    """

    def __init__(self, raw_tokenizer: Any, max_window: int = 24, anchor_tokens: int = 6):
        self._tokenizer = raw_tokenizer
        self._max_window = max(12, max_window)
        self._anchor_tokens = max(4, min(anchor_tokens, self._max_window // 2))
        self._window_ids: List[int] = []
        self._emitted_len: int = 0

    @property
    def has_tokens(self) -> bool:
        return bool(self._window_ids)

    def push(self, tok_id: int) -> str:
        self._window_ids.append(tok_id)
        decoded = self._tokenizer.decode(self._window_ids, skip_special_tokens=False)
        safe_decoded = decoded.rstrip("\ufffd")

        if len(safe_decoded) > self._emitted_len:
            chunk = safe_decoded[self._emitted_len :]
            self._emitted_len = len(safe_decoded)
        else:
            chunk = ""

        # 當尾端無未閉合的 UTF-8 殘缺字元且視窗達上限時，自動尋找落在合法 UTF-8 邊界的錨點無損裁切
        if len(self._window_ids) >= self._max_window and not decoded.endswith("\ufffd"):
            upper = min(self._anchor_tokens + 6, len(self._window_ids))
            for anchor_len in range(self._anchor_tokens, upper):
                tail_ids = self._window_ids[-anchor_len:]
                tail_decoded = self._tokenizer.decode(tail_ids, skip_special_tokens=False)
                if "\ufffd" not in tail_decoded and safe_decoded.endswith(tail_decoded):
                    self._window_ids = tail_ids
                    self._emitted_len = len(tail_decoded)
                    break

        return chunk


class _StreamStopFilter:
    """
    串流結束控制符攔截器：
    - 自動濾除 <bos> / <pad>
    - 暫存尾端疑似 STOP_STRINGS 的半截前綴（如 '<end_of'），一旦下一塊補齊 '<end_of_turn>' 立即無殘留截斷停止；
      若下一塊並非結束符（如 '<think>'），則立刻無損吐出暫存字元。
    """

    def __init__(self):
        self._pending = ""

    def feed(self, chunk: str) -> Tuple[str, bool]:
        cleaned = chunk.replace("<bos>", "").replace("<pad>", "")
        if not cleaned:
            return "", False

        buf = self._pending + cleaned
        hit_indices = [buf.find(s) for s in STOP_STRINGS if s in buf]
        if hit_indices:
            cut_idx = min(hit_indices)
            self._pending = ""
            return buf[:cut_idx], True

        max_k = min(_MAX_STOP_PREFIX_LEN, len(buf))
        for k in range(max_k, 0, -1):
            suffix = buf[-k:]
            if suffix in _STOP_PREFIXES:
                self._pending = suffix
                return buf[:-k], False

        self._pending = ""
        return buf, False

    def flush(self) -> str:
        rem = self._pending
        self._pending = ""
        for stop_tok in STOP_STRINGS:
            if stop_tok in rem:
                rem = rem.split(stop_tok)[0]
        return rem


# ==================== 3. 跨平台統一模型封裝類別 ====================
class MLXChatModel:
    # 全程序唯一的單一常駐 GPU 執行緒，確保 MLX Stream 與 CUDA Context 執行緒安全
    _gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GPU_Worker")
    _gpu_lock = threading.Lock()
    _gpu_stream: Optional[Any] = None

    @classmethod
    def _ensure_mlx_stream(cls):
        """在專用 GPU 執行緒內取得或建立固定的 Metal GPU Stream"""
        if cls._gpu_stream is None and BACKEND == "mlx":
            cls._gpu_stream = mx.default_stream(mx.gpu)
        return cls._gpu_stream

    def __init__(
        self,
        model_name_or_path: str,
        temperature: float = 0.35,
        top_p: float = 0.85,
        max_tokens: int = 4096,
        enable_vision: bool = True,
    ):
        self.model_name_or_path = model_name_or_path
        self.actual_model_id = resolve_model_id_for_backend(model_name_or_path)
        self.default_temperature = temperature
        self.default_top_p = top_p
        self.max_tokens = max_tokens

        self.is_vlm = False
        self.supports_vision = False
        self.processor: Optional[Any] = None
        self.vlm_config: Optional[Any] = None
        self._unloaded = False
        self._active_leases = 0
        self._lease_cond = threading.Condition()

        want_vision = (
            enable_vision
            and _backend_supports_vlm()
            and _is_multimodal_model_id(self.actual_model_id)
        )

        logger.info(
            f"正在載入模型 [{BACKEND.upper()}{'-VLM' if want_vision else ''}]: {self.actual_model_id}"
        )

        def _load_in_worker():
            if BACKEND == "mlx":
                stream = self._ensure_mlx_stream()
                with mx.stream(stream):
                    if want_vision and HAS_MLX_VLM:
                        try:
                            vlm_model, processor = vlm_load(self.actual_model_id)
                            vlm_cfg = vlm_load_config(self.actual_model_id)
                            tok = getattr(processor, "tokenizer", processor)
                            return vlm_model, tok, processor, vlm_cfg, True
                        except Exception as e:
                            logger.warning(
                                f"⚠️ mlx-vlm 載入 '{self.actual_model_id}' 失敗，自動降級為純文字 mlx-lm: {e}"
                            )
                    lm_model, lm_tok = mlx_load(self.actual_model_id)
                    return lm_model, lm_tok, None, None, False
            else:
                load_kwargs: Dict[str, Any] = {"device_map": "auto"}
                if torch.cuda.is_available():
                    if "bnb" not in self.actual_model_id.lower():
                        if "4bit" in model_name_or_path.lower():
                            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_compute_dtype=torch.bfloat16,
                                bnb_4bit_quant_type="nf4",
                            )
                        elif "8bit" in model_name_or_path.lower():
                            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                                load_in_8bit=True
                            )
                        else:
                            load_kwargs["torch_dtype"] = torch.bfloat16
                else:
                    load_kwargs["torch_dtype"] = torch.float32

                if want_vision and HAS_TORCH_VLM:
                    try:
                        processor = AutoProcessor.from_pretrained(self.actual_model_id)
                        vlm_model = AutoModelForImageTextToText.from_pretrained(
                            self.actual_model_id, **load_kwargs
                        )
                        vlm_model.eval()
                        tok = getattr(processor, "tokenizer", processor)
                        return vlm_model, tok, processor, None, True
                    except Exception as e:
                        logger.warning(
                            f"⚠️ PyTorch VLM 載入失敗，降級為純文字 CausalLM: {e}"
                        )

                tokenizer = AutoTokenizer.from_pretrained(self.actual_model_id)
                model = AutoModelForCausalLM.from_pretrained(
                    self.actual_model_id, **load_kwargs
                )
                model.eval()
                return model, tokenizer, None, None, False

        (
            self.model,
            self.tokenizer,
            self.processor,
            self.vlm_config,
            self.is_vlm,
        ) = self._gpu_executor.submit(_load_in_worker).result()
        self.supports_vision = self.is_vlm

        # 強制將 <end_of_turn>、<turn|> 等對話結束標記註冊進 Tokenizer 的 EOS 停止清單
        self._stop_token_ids = set()
        raw_tokenizer = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        unk_id = getattr(raw_tokenizer, "unk_token_id", None)

        if getattr(self.tokenizer, "eos_token_id", None) is not None:
            self._stop_token_ids.add(self.tokenizer.eos_token_id)

        for stop_str in STOP_STRINGS:
            try:
                if hasattr(self.tokenizer, "add_eos_token"):
                    self.tokenizer.add_eos_token(stop_str)
            except Exception:
                pass

            try:
                if hasattr(raw_tokenizer, "convert_tokens_to_ids"):
                    tid = raw_tokenizer.convert_tokens_to_ids(stop_str)
                    if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                        self._stop_token_ids.add(tid)
            except Exception:
                pass

            try:
                ids = raw_tokenizer.encode(stop_str, add_special_tokens=False)
                if len(ids) == 1 and ids[0] != unk_id:
                    self._stop_token_ids.add(ids[0])
            except Exception:
                pass

        for attr_name in ("_eos_token_ids", "eos_token_ids"):
            eos_set = getattr(self.tokenizer, attr_name, None)
            if isinstance(eos_set, set):
                eos_set.update(self._stop_token_ids)

        mode_tag = f"{BACKEND.upper()}{'-VLM' if self.is_vlm else ''}"
        logger.info(
            f"✅ 模型載入完成 [{mode_tag}]: {self.actual_model_id} "
            f"(Vision: {self.supports_vision}, Stop IDs: {self._stop_token_ids})"
        )

    @contextmanager
    def hold(self):
        """標記模型處於使用中（例如長流程研究或串流期間），防止中途被熱切換執行緒強行卸載"""
        with self._lease_cond:
            self._active_leases += 1
        try:
            yield self
        finally:
            with self._lease_cond:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0:
                    self._lease_cond.notify_all()

    def wait_until_idle(self, timeout: Optional[float] = 120.0) -> bool:
        """等待所有進行中的推論租約釋放後才允許卸載權重"""
        with self._lease_cond:
            if self._active_leases <= 0:
                return True
            logger.info(
                f"⏳ 等待模型 '{self.actual_model_id}' 完成進行中的推論任務 (active={self._active_leases})..."
            )
            return self._lease_cond.wait_for(lambda: self._active_leases <= 0, timeout=timeout)

    def unload(self):
        """主動斷開底層模型權重與 Processor/Tokenizer 參照，立即釋放顯存"""
        logger.info(f"🧹 正在卸載模型權重並釋放記憶體: {self.actual_model_id}")
        self._unloaded = True
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.vlm_config = None
        self.is_vlm = False
        self.supports_vision = False

    def _wants_thinking_mode(self) -> bool:
        """Gemma 4 / Qwen 3 等支援 CoT 的模型需要明確傳遞 enable_thinking 參數"""
        return check_model_supports_thinking(f"{self.model_name_or_path} {self.actual_model_id}")

    def _resolve_thinking_flag(self, enable_thinking: Optional[bool]) -> Optional[bool]:
        """非 CoT 模型回傳 None（不傳參數）；CoT 模型預設 True，並接受外部覆寫 True/False"""
        if not self._wants_thinking_mode():
            return None
        return True if enable_thinking is None else bool(enable_thinking)

    @staticmethod
    def _truncate_at_stop_strings(text: str) -> str:
        """一旦出現對話結束控制符，立即截斷後續所有腦補內容與重複標籤"""
        for stop_tok in STOP_STRINGS:
            if stop_tok in text:
                text = text.split(stop_tok)[0]
        for clean_tok in ("<bos>", "<pad>"):
            text = text.replace(clean_tok, "")
        return text

    @staticmethod
    def _normalize_messages(
        messages: Union[str, List[Dict[str, Any]], List[Any]]
    ) -> List[Dict[str, str]]:
        """將各式對話輸入標準化為 [{'role': ..., 'content': ...}]"""
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        if isinstance(messages, list):
            chat_msgs: List[Dict[str, str]] = []
            for m in messages:
                if isinstance(m, dict):
                    chat_msgs.append(
                        {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
                    )
                elif hasattr(m, "content"):
                    role_type = getattr(m, "type", "user")
                    role_map = {"system": "system", "human": "user", "ai": "assistant"}
                    chat_msgs.append(
                        {"role": role_map.get(role_type, "user"), "content": str(m.content)}
                    )
                else:
                    chat_msgs.append({"role": "user", "content": str(m)})
            return chat_msgs
        return [{"role": "user", "content": str(messages)}]

    @staticmethod
    def _merge_system_messages(chat_msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """供不支援獨立 system 角色的 Chat Template 將 system 併入第一則 user 訊息"""
        merged_msgs: List[Dict[str, Any]] = []
        sys_content = ""
        for msg in chat_msgs:
            if msg["role"] == "system":
                sys_content += str(msg["content"]) + "\n\n"
            elif msg["role"] == "user" and sys_content:
                if isinstance(msg["content"], list):
                    new_content = [{"type": "text", "text": sys_content}] + msg["content"]
                    merged_msgs.append({"role": "user", "content": new_content})
                else:
                    merged_msgs.append(
                        {"role": "user", "content": sys_content + str(msg["content"])}
                    )
                sys_content = ""
            else:
                merged_msgs.append(msg)
        if sys_content:
            merged_msgs.append({"role": "user", "content": sys_content})
        return merged_msgs

    def _apply_template_safe(
        self, host: Any, msgs: List[Dict[str, Any]], use_thinking: Optional[bool]
    ) -> str:
        """安全套用 Chat Template，支援 Gemma 4 的 enable_thinking (True/False) 與舊版自動降級"""
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if use_thinking is not None:
            kwargs["enable_thinking"] = use_thinking

        for candidate_msgs in (msgs, self._merge_system_messages(msgs)):
            try:
                return host.apply_chat_template(candidate_msgs, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                try:
                    return host.apply_chat_template(candidate_msgs, **kwargs)
                except Exception:
                    continue
            except Exception:
                continue

        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant: "

    def _format_messages(
        self,
        messages: Union[str, List[Dict[str, str]], List[Any]],
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """將純文字對話訊息轉換為 Chat Template 字串"""
        chat_msgs = self._normalize_messages(messages)

        if hasattr(self.tokenizer, "apply_chat_template"):
            return self._apply_template_safe(
                self.tokenizer,
                chat_msgs,
                use_thinking=self._resolve_thinking_flag(enable_thinking),
            )

        return (
            "\n".join(f"{m['role']}: {m['content']}" for m in chat_msgs)
            + "\nassistant: "
        )

    def _format_vlm_prompt(
        self,
        messages: Union[str, List[Dict[str, str]], List[Any]],
        num_images: int,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """為多模態視覺輸入套用含圖片佔位符的 Chat Template（兼容 Gemma 3 / Gemma 4 CoT 開關）"""
        use_thinking = self._resolve_thinking_flag(enable_thinking)
        if num_images <= 0:
            return self._format_messages(messages, enable_thinking=enable_thinking)

        chat_msgs = self._normalize_messages(messages)

        # 1. Apple Silicon (mlx-vlm) 優先呼叫官方 apply_chat_template
        if BACKEND == "mlx" and HAS_MLX_VLM and self.processor is not None:
            cfg = self.vlm_config or getattr(self.model, "config", None)
            vlm_tpl_kwargs: Dict[str, Any] = {"num_images": num_images}
            if use_thinking is not None and _VLM_TPL_ACCEPTS_THINKING:
                vlm_tpl_kwargs["enable_thinking"] = use_thinking

            for candidate_msgs in (chat_msgs, self._merge_system_messages(chat_msgs)):
                try:
                    return vlm_apply_chat_template(
                        self.processor,
                        cfg,
                        candidate_msgs,
                        **vlm_tpl_kwargs,
                    )
                except TypeError:
                    vlm_tpl_kwargs.pop("enable_thinking", None)
                    try:
                        return vlm_apply_chat_template(
                            self.processor,
                            cfg,
                            candidate_msgs,
                            **vlm_tpl_kwargs,
                        )
                    except Exception:
                        continue
                except Exception:
                    continue
            logger.warning("mlx-vlm apply_chat_template 降級至 Processor 原生模板")

        # 2. HuggingFace Processor 多模態結構化訊息（適用 PyTorch CUDA 及 MLX 備援）
        vlm_msgs: List[Dict[str, Any]] = [dict(m) for m in chat_msgs]
        last_user_idx = -1
        for idx in range(len(vlm_msgs) - 1, -1, -1):
            if vlm_msgs[idx]["role"] == "user":
                last_user_idx = idx
                break

        img_blocks = [{"type": "image"} for _ in range(num_images)]
        if last_user_idx >= 0:
            user_text = str(vlm_msgs[last_user_idx]["content"])
            vlm_msgs[last_user_idx]["content"] = img_blocks + [{"type": "text", "text": user_text}]
        else:
            vlm_msgs.append({"role": "user", "content": img_blocks + [{"type": "text", "text": ""}]})

        template_host = self.processor if hasattr(self.processor, "apply_chat_template") else self.tokenizer
        return self._apply_template_safe(template_host, vlm_msgs, use_thinking=use_thinking)

    def invoke(
        self,
        messages: Union[str, List[Dict[str, str]], List[Any]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        images: Optional[List[str]] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """同步單次推論（支援純文字與多模態圖片，並在 <end_of_turn> 精準停止）"""
        chunks = list(
            self.stream_invoke(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                images=images,
                enable_thinking=enable_thinking,
            )
        )
        return self._truncate_at_stop_strings("".join(chunks)).strip()

    def stream_invoke(
        self,
        messages: Union[str, List[Dict[str, str]], List[Any]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        images: Optional[List[str]] = None,
        stop_event: Optional[threading.Event] = None,
        enable_thinking: Optional[bool] = None,
    ) -> Iterator[str]:
        """跨平台逐字串流推論（自動依模型能力處理純文字／視覺多模態，支援即時中斷）"""
        if self._unloaded or self.model is None:
            logger.info(
                f"🔄 偵測到舊模型實例已卸載，自動重新取得共用實例: {self.model_name_or_path}"
            )
            fresh_llm = get_shared_llm(
                model_name_or_path=self.model_name_or_path,
                temperature=self.default_temperature,
                top_p=self.default_top_p,
                max_tokens=self.max_tokens,
            )
            yield from fresh_llm.stream_invoke(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                images=images,
                stop_event=stop_event,
                enable_thinking=enable_thinking,
            )
            return

        pil_images = decode_base64_images(images)
        if pil_images and not self.supports_vision:
            raise ValueError(
                f"目前載入的模型 ({self.model_name_or_path}) 不支援圖片辨識，請切換至 Gemma 3 (4B+) 或 Gemma 4。"
            )

        prompt = (
            self._format_vlm_prompt(messages, len(pil_images), enable_thinking=enable_thinking)
            if self.is_vlm
            else self._format_messages(messages, enable_thinking=enable_thinking)
        )
        temp = self.default_temperature if temperature is None else temperature
        tp = self.default_top_p if top_p is None else top_p
        tokens_limit = max_tokens or self.max_tokens

        local_stop = stop_event or threading.Event()
        token_queue: queue.Queue = queue.Queue()

        with self._lease_cond:
            self._active_leases += 1

        def _release_worker_lease():
            with self._lease_cond:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0:
                    self._lease_cond.notify_all()

        def _run_stream_in_worker():
            chunk_count = 0
            try:
                with self._gpu_lock:
                    if self._unloaded or self.model is None:
                        raise RuntimeError(f"模型 ({self.actual_model_id}) 已卸載，請重新發送請求。")

                    if BACKEND == "mlx":
                        stream = self._ensure_mlx_stream()
                        with mx.stream(stream):
                            stop_filter = _StreamStopFilter()
                            hit_stop = False
                            raw_tokenizer = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
                            sliding_decoder: Optional[_SlidingTokenDecoder] = (
                                _SlidingTokenDecoder(raw_tokenizer)
                                if (self.is_vlm and HAS_MLX_VLM and hasattr(raw_tokenizer, "decode"))
                                else None
                            )

                            if self.is_vlm and HAS_MLX_VLM:
                                vlm_gen_kwargs: Dict[str, Any] = {
                                    "image": pil_images if pil_images else None,
                                    "max_tokens": tokens_limit,
                                    "temperature": temp,
                                    "top_p": tp,
                                }
                                if _VLM_GEN_ACCEPTS_SKIP_SPECIAL:
                                    vlm_gen_kwargs["skip_special_tokens"] = False

                                gen_iter = vlm_stream_generate(
                                    self.model,
                                    self.processor,
                                    prompt,
                                    **vlm_gen_kwargs,
                                )
                            else:
                                sampler = make_sampler(temp=temp, top_p=tp)
                                gen_iter = mlx_stream_generate(
                                    self.model,
                                    self.tokenizer,
                                    prompt=prompt,
                                    max_tokens=tokens_limit,
                                    sampler=sampler,
                                )

                            for response in gen_iter:
                                if local_stop.is_set():
                                    break

                                raw_tok = getattr(response, "token", None)
                                tok_id: Optional[int] = None
                                if raw_tok is not None:
                                    try:
                                        tok_id = int(raw_tok)
                                    except (TypeError, ValueError):
                                        tok_id = None

                                if tok_id is not None and tok_id in self._stop_token_ids:
                                    hit_stop = True
                                    break

                                # O(1) 滑動視窗 UTF-8 安全增量解碼，消除長文推理 O(N^2) 重複解碼掉速
                                if sliding_decoder is not None and tok_id is not None:
                                    chunk = sliding_decoder.push(tok_id)
                                elif not (sliding_decoder is not None and sliding_decoder.has_tokens):
                                    chunk = response.text if hasattr(response, "text") else str(response)
                                else:
                                    chunk = ""

                                if not chunk:
                                    continue

                                emit_piece, should_stop = stop_filter.feed(chunk)
                                if emit_piece:
                                    chunk_count += 1
                                    token_queue.put(("token", str(emit_piece)))
                                if should_stop:
                                    hit_stop = True
                                    break

                            if not local_stop.is_set() and not hit_stop:
                                tail_rem = stop_filter.flush()
                                if tail_rem:
                                    chunk_count += 1
                                    token_queue.put(("token", str(tail_rem)))
                            mx.eval()
                    else:
                        if self.is_vlm and pil_images and self.processor is not None:
                            inputs = self.processor(
                                text=[prompt],
                                images=pil_images,
                                return_tensors="pt",
                            ).to(self.model.device)
                        else:
                            inputs = self.tokenizer(prompt, return_tensors="pt").to(
                                self.model.device
                            )

                        streamer = TextIteratorStreamer(
                            self.tokenizer,
                            skip_prompt=True,
                            skip_special_tokens=False,
                        )
                        eos_ids = (
                            list(self._stop_token_ids)
                            if self._stop_token_ids
                            else [self.tokenizer.eos_token_id]
                        )
                        gen_kwargs: Dict[str, Any] = dict(
                            **inputs,
                            streamer=streamer,
                            max_new_tokens=tokens_limit,
                            temperature=max(temp, 1e-4),
                            top_p=tp,
                            do_sample=(temp > 0),
                            eos_token_id=eos_ids,
                            pad_token_id=self.tokenizer.eos_token_id,
                        )
                        if _StopEventCriteria is not None and StoppingCriteriaList is not None:
                            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                                [_StopEventCriteria(local_stop)]
                            )

                        def _torch_gen():
                            try:
                                with torch.no_grad():
                                    self.model.generate(**gen_kwargs)
                            except Exception as gen_err:
                                if not local_stop.is_set():
                                    logger.error(f"[TORCH Generate] 推論異常: {gen_err}", exc_info=True)
                                    streamer.end()

                        gen_thread = threading.Thread(target=_torch_gen, daemon=True)
                        gen_thread.start()
                        stop_filter = _StreamStopFilter()
                        hit_stop = False
                        try:
                            for chunk in streamer:
                                if local_stop.is_set():
                                    break
                                emit_piece, should_stop = stop_filter.feed(chunk)
                                if emit_piece:
                                    chunk_count += 1
                                    token_queue.put(("token", str(emit_piece)))
                                if should_stop:
                                    hit_stop = True
                                    local_stop.set()
                                    break
                            if not local_stop.is_set() and not hit_stop:
                                tail_rem = stop_filter.flush()
                                if tail_rem:
                                    chunk_count += 1
                                    token_queue.put(("token", str(tail_rem)))
                        finally:
                            local_stop.set()
                            gen_thread.join(timeout=5.0)

                mode_tag = f"{BACKEND.upper()}{'-VLM' if self.is_vlm else ''}"
                logger.info(f"[{mode_tag}] 串流結束，共送出 {chunk_count} 個 chunk")
            except Exception as e:
                logger.error(f"[{BACKEND.upper()} Worker] 串流推論發生錯誤: {e}", exc_info=True)
                token_queue.put(("error", str(e)))
            finally:
                _release_worker_lease()
                token_queue.put(("eof", ""))

        try:
            self._gpu_executor.submit(_run_stream_in_worker)
        except Exception:
            _release_worker_lease()
            raise

        try:
            while True:
                kind, payload = token_queue.get()
                if kind == "eof":
                    break
                elif kind == "error":
                    raise RuntimeError(payload)
                elif kind == "token":
                    yield payload
        finally:
            # 若外部提早關閉 generator（例如使用者點擊停止輸出），立刻通知 GPU Worker 停工
            local_stop.set()


# ==================== 4. 記憶體清理與全域單例管理 ====================
def _clear_gpu_memory():
    """跨平台釋放 VRAM (CUDA) 或 Unified Memory (Metal / MPS)"""
    gc.collect()
    if BACKEND == "mlx":
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    try:
        import torch as _torch

        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
            _torch.cuda.ipc_collect()
        elif hasattr(_torch, "mps") and hasattr(_torch.mps, "empty_cache"):
            if hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                _torch.mps.empty_cache()
    except Exception:
        pass


_shared_llm_instance: Optional[MLXChatModel] = None
_instance_lock = threading.Lock()

_memory_llm_instance: Optional[MLXChatModel] = None
_memory_lock = threading.Lock()


def get_shared_llm(
    model_name_or_path: Optional[str] = None,
    temperature: float = 0.35,
    top_p: float = 0.85,
    max_tokens: int = 4096,
) -> MLXChatModel:
    """取得或動態切換全域共用的主模型實例（嚴格保證等待進行中任務完成並先卸載舊權重、再載入新模型）"""
    global _shared_llm_instance
    with _instance_lock:
        if not model_name_or_path:
            from config import CHAT_MODEL

            model_name_or_path = CHAT_MODEL

        if (
            _shared_llm_instance is None
            or _shared_llm_instance._unloaded
            or _shared_llm_instance.model_name_or_path != model_name_or_path
        ):
            if _shared_llm_instance is not None:
                logger.info(
                    f"🔄 動態切換模型: {_shared_llm_instance.model_name_or_path} -> {model_name_or_path}"
                )
                old_instance = _shared_llm_instance
                _shared_llm_instance = None

                # 等待舊模型完成任何持有的推論租約，避免中途把權重清空導致背景任務崩潰
                old_instance.wait_until_idle(timeout=120.0)

                def _cleanup_in_worker():
                    nonlocal old_instance
                    with MLXChatModel._gpu_lock:
                        old_instance.unload()
                        del old_instance
                        _clear_gpu_memory()

                MLXChatModel._gpu_executor.submit(_cleanup_in_worker).result()

            _shared_llm_instance = MLXChatModel(
                model_name_or_path=model_name_or_path,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                enable_vision=True,
            )
        else:
            # 複用同一模型時，同步更新呼叫端要求的預設生成參數
            _shared_llm_instance.default_temperature = temperature
            _shared_llm_instance.default_top_p = top_p
            _shared_llm_instance.max_tokens = max_tokens

        return _shared_llm_instance


def get_memory_llm(model_name_or_path: Optional[str] = None) -> MLXChatModel:
    """取得或動態切換常駐的輕量級輔助模型 (預設 gemma-3-1b-it-4bit，強制純文字模式)"""
    global _memory_llm_instance
    target_model = (model_name_or_path or MEMORY_MODEL_ID).strip()

    with _memory_lock:
        if (
            _memory_llm_instance is None
            or _memory_llm_instance._unloaded
            or _memory_llm_instance.model_name_or_path != target_model
        ):
            if _memory_llm_instance is not None:
                logger.info(
                    f"🔄 切換記憶輔助模型: {_memory_llm_instance.model_name_or_path} -> {target_model}"
                )
                old_mem = _memory_llm_instance
                _memory_llm_instance = None
                old_mem.wait_until_idle(timeout=60.0)

                def _cleanup_mem():
                    nonlocal old_mem
                    with MLXChatModel._gpu_lock:
                        old_mem.unload()
                        del old_mem
                        _clear_gpu_memory()

                MLXChatModel._gpu_executor.submit(_cleanup_mem).result()

            _memory_llm_instance = MLXChatModel(
                model_name_or_path=target_model,
                temperature=0.2,
                top_p=0.85,
                max_tokens=512,
                enable_vision=False,
            )
        return _memory_llm_instance


# ==================== 5. 全程序共用且執行緒安全的 Embedding 單例 ====================
def _detect_embed_device() -> str:
    try:
        import torch as _torch

        if _torch.cuda.is_available():
            return "cuda"
        if hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class ThreadSafeEmbedder:
    """
    執行緒安全的 SentenceTransformer 共用封裝：
    - 統一供 MemorySystemManager、LocalFileRAGManager 與 Researcher RAGPipeline 共用唯一實例，消除 3 倍重複記憶體佔用。
    - 對 .encode() 加鎖，避免多執行緒同時操作 PyTorch MPS / CUDA 引發 Command Buffer 競爭崩潰。
    - 支援主動卸載釋放 RAM，下次呼叫 .encode() 時自動無縫延遲重載。
    """

    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device or _detect_embed_device()
        self._encode_lock = threading.Lock()
        self._model: Optional[Any] = None
        self._load_model()

    def _load_model(self) -> None:
        from sentence_transformers import SentenceTransformer

        logger.info(f"🧠 載入全域共用 Embedding 模型: {self.model_name} (Device: {self.device})")
        # 降低 httpx / httpx2 日誌層級，避免 HF Hub 探測選用檔案的 404 訊息洗版
        for _noisy in ("httpx", "httpx2"):
            logging.getLogger(_noisy).setLevel(logging.WARNING)
        # 優先讀取本機 HuggingFace 快取（零聯網、啟動更快、不觸發 HF_TOKEN 警告），缺檔才聯網下載
        try:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=True,
            )
        except Exception:
            logger.info(f"🌐 本機快取未命中，正在從 HuggingFace 下載 Embedding 模型: {self.model_name}")
            self._model = SentenceTransformer(self.model_name, device=self.device)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> bool:
        with self._encode_lock:
            if self._model is None:
                return False
            logger.info(f"🧹 正在卸載共用 Embedding 模型並釋放記憶體: {self.model_name}")
            self._model = None
            _clear_gpu_memory()
            return True

    def encode(self, sentences: Any, *args: Any, **kwargs: Any) -> Any:
        with self._encode_lock:
            if self._model is None:
                self._load_model()
            return self._model.encode(sentences, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        with self._encode_lock:
            if self._model is None:
                self._load_model()
            return getattr(self._model, name)


_shared_embedders: Dict[str, ThreadSafeEmbedder] = {}
_embedder_lock = threading.Lock()


def get_shared_embedder(
    embed_model_name: str = "BAAI/bge-small-zh-v1.5",
) -> ThreadSafeEmbedder:
    """取得全程序唯一的執行緒安全 Embedding 模型實例"""
    key = (embed_model_name or "BAAI/bge-small-zh-v1.5").strip()
    with _embedder_lock:
        if key not in _shared_embedders:
            _shared_embedders[key] = ThreadSafeEmbedder(key)
        return _shared_embedders[key]


# ==================== 6. 本機系統記憶體、駐留模型監控與一鍵卸載 ====================
def get_system_memory_info() -> Dict[str, Any]:
    """跨平台取得系統記憶體使用量（優先 psutil，無安裝時自動使用 macOS vm_stat/sysctl 或 Linux /proc/meminfo）"""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        total = int(vm.total)
        avail = int(vm.available)
        used = max(0, total - avail)
        pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "total_bytes": total,
            "used_bytes": used,
            "available_bytes": avail,
            "percent": pct,
            "unified": bool(IS_APPLE_SILICON),
        }
    except Exception:
        pass

    # macOS 零依賴讀取（與活動監視器一致：Active + Wired + Compressed）
    if sys.platform == "darwin":
        try:
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
            page_size = 16384 if IS_APPLE_SILICON else 4096
            m_ps = re.search(r"page size of (\d+) bytes", vm_out)
            if m_ps:
                page_size = int(m_ps.group(1))

            def _pages(label: str) -> int:
                m = re.search(rf"^{re.escape(label)}:\s+(\d+)\.", vm_out, re.MULTILINE)
                return int(m.group(1)) if m else 0

            active = _pages("Pages active")
            wired = _pages("Pages wired down")
            compressed = _pages("Pages occupied by compressor")
            used = max(0, min(total, (active + wired + compressed) * page_size))
            avail = max(0, total - used)
            pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
            return {
                "total_bytes": total,
                "used_bytes": used,
                "available_bytes": avail,
                "percent": pct,
                "unified": bool(IS_APPLE_SILICON),
            }
        except Exception as e:
            logger.debug(f"[SysMem] macOS vm_stat 讀取失敗: {e}")

    # Linux 零依賴讀取 /proc/meminfo
    try:
        meminfo: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val_tokens = parts[1].strip().split()
                    if val_tokens and val_tokens[0].isdigit():
                        meminfo[key] = int(val_tokens[0]) * 1024
        total = meminfo.get("MemTotal", 0)
        avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        used = max(0, total - avail)
        pct = round((used / total) * 100.0, 1) if total > 0 else 0.0
        return {
            "total_bytes": total,
            "used_bytes": used,
            "available_bytes": avail,
            "percent": pct,
            "unified": False,
        }
    except Exception:
        return {
            "total_bytes": 0,
            "used_bytes": 0,
            "available_bytes": 0,
            "percent": 0.0,
            "unified": bool(IS_APPLE_SILICON),
        }


def get_process_rss_bytes() -> int:
    """取得目前 Python 後端行程實際常駐記憶體 (RSS bytes)"""
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                text=True,
                timeout=2,
            ).strip()
            if out.isdigit():
                return int(out) * 1024
        except Exception:
            pass

    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    except Exception:
        pass
    return 0


def get_mlx_memory_info() -> Optional[Dict[str, int]]:
    """取得 Apple Silicon MLX Metal 當前活躍／快取／峰值記憶體（非 MLX 環境回傳 None）"""
    if BACKEND != "mlx":
        return None
    try:
        active = 0
        cache = 0
        peak = 0
        if hasattr(mx, "get_active_memory"):
            active = int(mx.get_active_memory())
            cache = int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0
            peak = int(mx.get_peak_memory()) if hasattr(mx, "get_peak_memory") else 0
        elif hasattr(mx, "metal") and hasattr(mx.metal, "get_active_memory"):
            active = int(mx.metal.get_active_memory())
            cache = int(mx.metal.get_cache_memory()) if hasattr(mx.metal, "get_cache_memory") else 0
            peak = int(mx.metal.get_peak_memory()) if hasattr(mx.metal, "get_peak_memory") else 0
        return {
            "active_bytes": active,
            "cache_bytes": cache,
            "peak_bytes": peak,
            "total_bytes": active + cache,
        }
    except Exception:
        return None


def get_loaded_models_status() -> Dict[str, Any]:
    """彙整目前駐留於記憶體中的所有模型、系統記憶體與 MLX GPU 記憶體狀態"""
    models: List[Dict[str, Any]] = []

    chat_inst = _shared_llm_instance
    if chat_inst is not None and not chat_inst._unloaded and chat_inst.model is not None:
        models.append(
            {
                "role": "chat",
                "role_label": "主聊天模型 (Chat LLM)",
                "model_id": chat_inst.model_name_or_path,
                "actual_model_id": chat_inst.actual_model_id,
                "active_leases": int(getattr(chat_inst, "_active_leases", 0)),
                "busy": int(getattr(chat_inst, "_active_leases", 0)) > 0,
                "supports_vision": bool(chat_inst.supports_vision),
                "device": "Apple Metal (MLX)" if BACKEND == "mlx" else "PyTorch",
            }
        )

    mem_inst = _memory_llm_instance
    if mem_inst is not None and not mem_inst._unloaded and mem_inst.model is not None:
        models.append(
            {
                "role": "memory",
                "role_label": "背景記憶模型 (Memory LLM)",
                "model_id": mem_inst.model_name_or_path,
                "actual_model_id": mem_inst.actual_model_id,
                "active_leases": int(getattr(mem_inst, "_active_leases", 0)),
                "busy": int(getattr(mem_inst, "_active_leases", 0)) > 0,
                "supports_vision": False,
                "device": "Apple Metal (MLX)" if BACKEND == "mlx" else "PyTorch",
            }
        )

    with _embedder_lock:
        for emb in _shared_embedders.values():
            if emb.is_loaded:
                models.append(
                    {
                        "role": "embedder",
                        "role_label": "向量檢索模型 (Embedding)",
                        "model_id": emb.model_name,
                        "actual_model_id": emb.model_name,
                        "active_leases": 0,
                        "busy": False,
                        "supports_vision": False,
                        "device": str(emb.device).upper(),
                    }
                )

    return {
        "backend": BACKEND,
        "is_apple_silicon": bool(IS_APPLE_SILICON),
        "system_memory": get_system_memory_info(),
        "process_rss_bytes": get_process_rss_bytes(),
        "mlx_memory": get_mlx_memory_info(),
        "models": models,
        "loaded_count": len(models),
    }


def unload_resident_models(target: str = "all") -> Dict[str, Any]:
    """
    安全卸載駐留中的模型以立即釋放系統 RAM / Metal Unified Memory：
    - target: "all" | "chat" | "memory" | "embedder" | "cache_only"
    - 若目標模型正有推論租約進行中，會安全略過並回報 skipped_busy，絕不中途中斷推論導致崩潰。
    """
    global _shared_llm_instance, _memory_llm_instance

    scope = (target or "all").strip().lower()
    before_rss = get_process_rss_bytes()
    before_mlx = (get_mlx_memory_info() or {}).get("total_bytes", 0)

    unloaded: List[Dict[str, str]] = []
    skipped_busy: List[Dict[str, str]] = []

    if scope in ("all", "chat"):
        old_chat: Optional[MLXChatModel] = None
        with _instance_lock:
            inst = _shared_llm_instance
            if inst is not None and not inst._unloaded and inst.model is not None:
                if int(getattr(inst, "_active_leases", 0)) > 0:
                    skipped_busy.append({"role": "chat", "model_id": inst.model_name_or_path})
                else:
                    old_chat = inst
                    _shared_llm_instance = None
        if old_chat is not None:
            model_id = old_chat.model_name_or_path

            def _do_unload_chat():
                nonlocal old_chat
                with MLXChatModel._gpu_lock:
                    old_chat.unload()
                    del old_chat
                    _clear_gpu_memory()

            MLXChatModel._gpu_executor.submit(_do_unload_chat).result()
            unloaded.append({"role": "chat", "model_id": model_id})

    if scope in ("all", "memory"):
        old_mem: Optional[MLXChatModel] = None
        with _memory_lock:
            inst = _memory_llm_instance
            if inst is not None and not inst._unloaded and inst.model is not None:
                if int(getattr(inst, "_active_leases", 0)) > 0:
                    skipped_busy.append({"role": "memory", "model_id": inst.model_name_or_path})
                else:
                    old_mem = inst
                    _memory_llm_instance = None
        if old_mem is not None:
            model_id = old_mem.model_name_or_path

            def _do_unload_mem():
                nonlocal old_mem
                with MLXChatModel._gpu_lock:
                    old_mem.unload()
                    del old_mem
                    _clear_gpu_memory()

            MLXChatModel._gpu_executor.submit(_do_unload_mem).result()
            unloaded.append({"role": "memory", "model_id": model_id})

    if scope in ("all", "embedder"):
        with _embedder_lock:
            embedders_snapshot = list(_shared_embedders.values())
        for emb in embedders_snapshot:
            if emb.unload():
                unloaded.append({"role": "embedder", "model_id": emb.model_name})

    # 無論有沒有卸載模型，都清一次 Python GC 與 Metal/CUDA Cache
    _clear_gpu_memory()

    after_rss = get_process_rss_bytes()
    after_mlx = (get_mlx_memory_info() or {}).get("total_bytes", 0)
    freed_rss = max(0, before_rss - after_rss)
    freed_mlx = max(0, before_mlx - after_mlx)

    return {
        "target": scope,
        "unloaded": unloaded,
        "skipped_busy": skipped_busy,
        "freed_rss_bytes": freed_rss,
        "freed_mlx_bytes": freed_mlx,
        "status": get_loaded_models_status(),
    }