import asyncio
import os
import uuid
from typing import Optional

import httpx
from config import AUDIO_DIR, VOICEVOX_URL  # 從 config 匯入


class TTS:
    def __init__(self, speaker_id: int = 58):
        self.speaker_id = speaker_id
        self.audio_dir = AUDIO_DIR  # 使用 config 的變數
        os.makedirs(self.audio_dir, exist_ok=True)
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient()
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def synthesize_to_file(self, text: str) -> str:
        client = self._get_client()

        # Step 1: audio_query
        try:
            resp = await client.post(
                f"{VOICEVOX_URL}/audio_query",
                params={"text": text, "speaker": self.speaker_id},
                timeout=15.0,  # 設定超時避免卡死
            )
            resp.raise_for_status()  # 檢查 HTTP 錯誤
            query = resp.json()
        except Exception as e:
            raise RuntimeError(f"audio_query failed: {e}")

        # Step 2: synthesis
        try:
            synth_resp = await client.post(
                f"{VOICEVOX_URL}/synthesis",
                params={"speaker": self.speaker_id},
                headers={"Content-Type": "application/json"},
                json=query,  # httpx 支援直接傳 json
                timeout=60.0,  # 生成音檔可能比較久
            )
            synth_resp.raise_for_status()
        except Exception as e:
            raise RuntimeError(f"synthesis failed: {e}")

        # Step 3: Save as a wav file (offload file write to thread)
        filename = f"{uuid.uuid4().hex}.wav"
        filepath = os.path.join(self.audio_dir, filename)
        content = synth_resp.content

        def _write_wav() -> None:
            with open(filepath, "wb") as f:
                f.write(content)

        await asyncio.to_thread(_write_wav)
        return f"/static/audio/{filename}"