"""
统一配置管理
所有模型路径通过环境变量注入，方便离线环境按需切换模型
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # ── TTS 模型路径（MeloTTS 中英文 VITS ONNX）────────────────────────────
    TTS_MODEL:   str = "/models/tts/model.onnx"
    TTS_LEXICON: str = "/models/tts/lexicon.txt"
    TTS_TOKENS:  str = "/models/tts/tokens.txt"
    TTS_DATA_DIR: str = ""          # espeak-ng-data 目录，中文 VITS 不需要，留空即可
    # 合成参数
    TTS_SPEAKER_ID:    int   = 0    # MeloTTS ZH 只有 speaker 0
    TTS_SPEED:         float = 1.0
    TTS_SAMPLE_RATE:   int   = 44100
    # 每次推送给前端的 PCM 帧大小（字节），影响首帧延迟
    TTS_CHUNK_FRAMES:  int   = 4096  # ~93ms @44100

    # ── ASR 模型路径（SenseVoice int8，中英文）──────────────────────────────
    ASR_MODEL: str = "/models/asr/model.onnx"
    ASR_TOKENS: str = "/models/asr/tokens.txt"
    # 流式 ASR 分块大小（毫秒），越小延迟越低但 CPU 占用越高
    ASR_CHUNK_MS: int = 200

    # ── 服务配置 ─────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "info"
    THREADS_NUM: int = 4

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
