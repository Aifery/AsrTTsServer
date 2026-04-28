"""
TTS 引擎封装
- 单例模式，模型只加载一次
- split_sentences()：按标点分句，适配 LLM 流式输出
- synthesize_stream()：逐帧 yield PCM bytes，供 WebSocket 推送
"""
import re
import logging
import numpy as np
import sherpa_onnx
from typing import Generator
from .config import settings

logger = logging.getLogger(__name__)


class TTSEngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def initialize(self):
        if self._initialized:
            return
        logger.info("正在加载 TTS 模型...")
        vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=settings.TTS_MODEL,
            lexicon=settings.TTS_LEXICON,
            tokens=settings.TTS_TOKENS,
            data_dir=settings.TTS_DATA_DIR,
            # 标准推荐值
            noise_scale=0.667,
            noise_scale_w=0.8,
            length_scale=1.0 / settings.TTS_SPEED,
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(vits=vits_cfg, num_threads=settings.THREADS_NUM)
        tts_cfg = sherpa_onnx.OfflineTtsConfig(model=model_cfg,
                                               rule_fsts="/models/tts/number.fst,/models/tts/date.fst",
                                               max_num_sentences=1)
        self._tts = sherpa_onnx.OfflineTts(tts_cfg)
        self._initialized = True
        logger.info(f"TTS 模型加载完成，采样率: {self._tts.sample_rate}")

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    def synthesize_stream(self, text: str) -> Generator[bytes, None, None]:
        """
        合成单句文本，以 PCM int16 bytes 分块 yield
        前端用 Int16Array 接收后转 Float32 喂给 Web Audio API
        """
        if not text.strip():
            return

        audio = self._tts.generate(text, sid=settings.TTS_SPEAKER_ID, speed=settings.TTS_SPEED)
        # audio.samples 是 float32 numpy array，范围 [-1, 1]
        samples = np.array(audio.samples, dtype=np.float32)

        # 转为 int16 PCM
        pcm = (samples * 32767).clip(-32768, 32767).astype(np.int16)
        raw = pcm.tobytes()

        # 分块推送
        chunk = settings.TTS_CHUNK_FRAMES * 2  # int16 = 2 bytes/frame
        for i in range(0, len(raw), chunk):
            yield raw[i: i + chunk]


# ── 工具函数 ──────────────────────────────────────────────────────────────────

# 中文句子结束标点（含英文标点兼容）
_SENTENCE_END = re.compile(r'(?<=[。！？!?])|(?<=[，,；;])(?=.{5,})')
# 最短送 TTS 的字符数（避免单字或两字频繁调用）
MIN_SENTENCE_LEN = 4


def split_sentences(text: str) -> list[str]:
    """
    将文本按标点切分成若干句子
    使用场景：LLM 已输出完整文本时批量切分
    """
    parts = _SENTENCE_END.split(text)
    result = []
    buf = ""
    for p in parts:
        buf += p
        if len(buf.strip()) >= MIN_SENTENCE_LEN and re.search(r'[。！？!?,，；;]', buf):
            result.append(buf.strip())
            buf = ""
    if buf.strip():
        result.append(buf.strip())
    return [s for s in result if s]


def should_flush(buffer: str) -> bool:
    """
    判断 LLM 流式输出的缓冲区是否应该送 TTS
    在前端分句时调用：遇到句末标点且长度够就触发
    """
    stripped = buffer.strip()
    return len(stripped) >= MIN_SENTENCE_LEN and bool(
        re.search(r'[。！？!?]$', stripped)
    )


tts_engine = TTSEngine()
