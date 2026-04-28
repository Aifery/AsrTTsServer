"""
sherpa-voice-service
提供 TTS（WebSocket 流式）和 ASR（WebSocket + REST）接口
"""
import asyncio
import logging
import json
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .config import settings
from .tts_engine import tts_engine, split_sentences
from .asr_engine import asr_engine

logging.basicConfig(level=settings.LOG_LEVEL.upper())
logger = logging.getLogger(__name__)


# ── 启动时加载模型 ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("服务启动，加载模型...")
    # 在线程池中初始化（避免阻塞事件循环）
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, tts_engine.initialize)
    await loop.run_in_executor(None, asr_engine.initialize)
    logger.info("所有模型加载完成，服务就绪")
    yield
    logger.info("服务关闭")


app = FastAPI(title="Sherpa Voice Service", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境替换为前端域名
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 健康检查 ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "tts_ready": tts_engine._initialized,
        "asr_ready": asr_engine._initialized,
        "tts_sample_rate": tts_engine.sample_rate if tts_engine._initialized else None,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# TTS 接口
# ═══════════════════════════════════════════════════════════════════════════════

class TTSRequest(BaseModel):
    text: str
    speed: float = 1.0


@app.post("/tts/synthesize")
async def tts_synthesize(req: TTSRequest):
    """
    REST 接口：返回完整 WAV 文件（适合短文本/测试）
    响应头包含 X-Sample-Rate 供前端参考
    """
    if not req.text.strip():
        raise HTTPException(400, "text 不能为空")

    def generate():
        import io, wave, struct
        # 收集所有 PCM 帧
        all_pcm = b"".join(tts_engine.synthesize_stream(req.text))
        # 包装成 WAV
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)      # int16
            wf.setframerate(tts_engine.sample_rate)
            wf.writeframes(all_pcm)
        buf.seek(0)
        yield buf.read()

    return StreamingResponse(
        generate(),
        media_type="audio/wav",
        headers={"X-Sample-Rate": str(tts_engine.sample_rate)},
    )


@app.websocket("/ws/tts")
async def ws_tts(websocket: WebSocket):
    """
    WebSocket TTS 流式接口

    协议：
      客户端发送 JSON: {"text": "要合成的句子"}
      服务端返回：
        - binary frames: PCM int16 字节流（可直接喂 Web Audio API）
        - JSON {"type": "done", "duration_ms": 1234} 表示本句合成结束
        - JSON {"type": "error", "msg": "..."} 出错时

    前端可以连接一次，多次发送句子，保持长连接。
    """
    await websocket.accept()
    logger.info(f"WS TTS 连接建立: {websocket.client}")
    loop = asyncio.get_event_loop()

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
                text = data.get("text", "").strip()
            except Exception:
                text = raw.strip()

            if not text:
                continue

            logger.debug(f"TTS 合成: {text[:30]}...")

            try:
                # 在线程池中执行 CPU 密集型推理，不阻塞事件循环
                def _synth():
                    chunks = list(tts_engine.synthesize_stream(text))
                    return chunks

                chunks = await loop.run_in_executor(None, _synth)

                # 推送 PCM 帧
                frame_count = 0
                for chunk in chunks:
                    await websocket.send_bytes(chunk)
                    frame_count += len(chunk) // 2  # int16

                # 推送完成信号
                duration_ms = int(frame_count / tts_engine.sample_rate * 1000)
                await websocket.send_text(json.dumps({
                    "type": "done",
                    "duration_ms": duration_ms
                }))

            except Exception as e:
                logger.error(f"TTS 合成失败: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "msg": str(e)
                }))

    except WebSocketDisconnect:
        logger.info(f"WS TTS 连接断开: {websocket.client}")


# ═══════════════════════════════════════════════════════════════════════════════
# ASR 接口
# ═══════════════════════════════════════════════════════════════════════════════

class ASRRequest(BaseModel):
    # base64 编码的 int16 PCM，或直接传 base64 WAV
    audio_base64: str
    sample_rate: int = 16000


@app.post("/asr/recognize")
async def asr_recognize(req: ASRRequest):
    """
    REST 接口：上传整段音频，返回识别结果（适合用户停止说话后一次性识别）
    """
    import base64
    try:
        raw = base64.b64decode(req.audio_base64)
        loop = asyncio.get_event_loop()
        text = await loop.run_in_executor(
            None, asr_engine.recognize_bytes, raw, req.sample_rate
        )
        return {"text": text}
    except Exception as e:
        raise HTTPException(500, f"ASR 识别失败: {e}")


@app.websocket("/ws/asr")
async def ws_asr(websocket: WebSocket):
    """
    WebSocket ASR 流式接口

    协议：
      客户端持续发送 binary: PCM int16 音频块（每块约 200ms，16000Hz）
      客户端发送 JSON: {"type": "end"} 表示本次说话结束，触发最终识别
      服务端返回：
        - JSON {"type": "partial", "text": "..."} 中间结果（可选展示）
        - JSON {"type": "final", "text": "..."}   最终识别结果
    """
    await websocket.accept()
    logger.info(f"WS ASR 连接建立: {websocket.client}")
    loop = asyncio.get_event_loop()

    audio_buf = bytearray()

    try:
        while True:
            msg = await websocket.receive()

            if "bytes" in msg and msg["bytes"]:
                # 累积音频数据
                audio_buf.extend(msg["bytes"])

            elif "text" in msg:
                try:
                    data = json.loads(msg["text"])
                except Exception:
                    continue

                if data.get("type") == "end":
                    # 用户停止说话，识别整段
                    if len(audio_buf) < 1600:  # 至少 50ms 才识别
                        await websocket.send_text(json.dumps({
                            "type": "final", "text": ""
                        }))
                        audio_buf.clear()
                        continue

                    buf_copy = bytes(audio_buf)
                    audio_buf.clear()

                    text = await loop.run_in_executor(
                        None, asr_engine.recognize_bytes, buf_copy, 16000
                    )
                    await websocket.send_text(json.dumps({
                        "type": "final",
                        "text": text
                    }))
                    logger.debug(f"ASR 结果: {text}")

    except WebSocketDisconnect:
        logger.info(f"WS ASR 连接断开: {websocket.client}")
