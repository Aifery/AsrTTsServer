"""
ASR 引擎封装（SenseVoice int8 离线模型）
- 支持整段音频识别（REST /asr/recognize）
- 支持流式 VAD + 识别（WebSocket /ws/asr）
"""
import logging
import numpy as np
import sherpa_onnx
from .config import settings

logger = logging.getLogger(__name__)


class ASREngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def initialize(self):
        if self._initialized:
            return
        logger.info("正在加载 ASR 模型（SenseVoice）...")

        try:
            # 直接使用官方推荐的静态方法初始化
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=settings.ASR_MODEL,    # 指向 model.int8.onnx
                tokens=settings.ASR_TOKENS,  # 指向 tokens.txt
                language="auto",             # 自动检测中英文
                use_itn=True,                # 开启逆文本归一化
                num_threads=settings.THREADS_NUM,  # 线程数
                debug=False                  # 调试模式
            )
            
            self._initialized = True
            logger.info("ASR 模型加载完成")
        except Exception as e:
            logger.error(f"ASR 模型加载失败: {e}")
            raise e

    def recognize(self, pcm_float32: np.ndarray, sample_rate: int = 16000) -> str:
        """
        识别一段 PCM float32 音频（范围 -1 到 1）
        返回识别文本
        """
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, pcm_float32)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def recognize_bytes(self, raw_bytes: bytes, sample_rate: int = 16000) -> str:
        """
        识别 int16 PCM bytes（前端 MediaRecorder 或 ScriptProcessor 的原始输出）
        """
        int16 = np.frombuffer(raw_bytes, dtype=np.int16)
        float32 = int16.astype(np.float32) / 32768.0
        return self.recognize(float32, sample_rate)


asr_engine = ASREngine()
