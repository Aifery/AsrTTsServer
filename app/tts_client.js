/**
 * TTS WebSocket 客户端示例
 * 适配你的架构：LLM 流式文字 → 前端分句 → WS 送 TTS → Web Audio 播放
 *
 * 使用方式：
 *   const tts = new TTSClient('ws://localhost:8001/ws/tts');
 *   tts.speak("你好，这是第一句。");
 *   tts.speak("这是第二句，会排队播放。");
 */
class TTSClient {
  constructor(wsUrl, sampleRate = 44100) {
    this.wsUrl = wsUrl;
    this.sampleRate = sampleRate;
    this.ws = null;
    this.audioCtx = null;
    this.playQueue = [];          // 待播放的 AudioBuffer 队列
    this.isPlaying = false;
    this.pcmBuffer = [];          // 累积当前句子的 PCM 块
    this._connect();
  }

  _connect() {
    this.ws = new WebSocket(this.wsUrl);
    this.ws.binaryType = 'arraybuffer';

    this.ws.onopen = () => console.log('[TTS] WebSocket 已连接');
    this.ws.onerror = (e) => console.error('[TTS] WS 错误', e);
    this.ws.onclose = () => {
      console.warn('[TTS] WS 断开，3秒后重连...');
      setTimeout(() => this._connect(), 3000);
    };

    this.ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        // PCM int16 帧：累积到当前句子的缓冲区
        this.pcmBuffer.push(new Int16Array(event.data));
      } else {
        const msg = JSON.parse(event.data);
        if (msg.type === 'done') {
          // 本句合成完毕，把累积的 PCM 转成 AudioBuffer 入队
          this._flushPCMToQueue();
        } else if (msg.type === 'error') {
          console.error('[TTS] 合成错误:', msg.msg);
          this.pcmBuffer = [];
        }
      }
    };
  }

  _getAudioContext() {
    if (!this.audioCtx || this.audioCtx.state === 'closed') {
      this.audioCtx = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: this.sampleRate
      });
    }
    return this.audioCtx;
  }

  _flushPCMToQueue() {
    if (this.pcmBuffer.length === 0) return;

    // 合并所有 int16 块
    const totalLen = this.pcmBuffer.reduce((s, c) => s + c.length, 0);
    const merged = new Int16Array(totalLen);
    let offset = 0;
    for (const chunk of this.pcmBuffer) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.pcmBuffer = [];

    // 转 Float32
    const float32 = new Float32Array(merged.length);
    for (let i = 0; i < merged.length; i++) {
      float32[i] = merged[i] / 32768.0;
    }

    // 创建 AudioBuffer
    const ctx = this._getAudioContext();
    const buf = ctx.createBuffer(1, float32.length, this.sampleRate);
    buf.copyToChannel(float32, 0);

    this.playQueue.push(buf);
    this._playNext();
  }

  _playNext() {
    if (this.isPlaying || this.playQueue.length === 0) return;

    const ctx = this._getAudioContext();
    const buf = this.playQueue.shift();
    const source = ctx.createBufferSource();
    source.buffer = buf;
    source.connect(ctx.destination);

    this.isPlaying = true;
    source.onended = () => {
      this.isPlaying = false;
      this._playNext();  // 播完自动播下一句
    };
    source.start();
  }

  /**
   * 发送文本给 TTS 合成并排队播放
   * @param {string} text  单句文本（已经过前端分句处理）
   */
  speak(text) {
    if (!text || !text.trim()) return;
    if (this.ws.readyState !== WebSocket.OPEN) {
      console.warn('[TTS] WS 未连接，忽略:', text);
      return;
    }
    this.ws.send(JSON.stringify({ text }));
  }

  /** 停止播放并清空队列 */
  stop() {
    this.playQueue = [];
    this.pcmBuffer = [];
    if (this.audioCtx) {
      this.audioCtx.close();
      this.audioCtx = null;
    }
    this.isPlaying = false;
  }
}


// ── LLM 流式输出 → 分句 → TTS 示例 ─────────────────────────────────────────
class LLMStreamToTTS {
  constructor(ttsClient) {
    this.tts = ttsClient;
    this.textBuffer = '';
    // 触发 TTS 的标点
    this.FLUSH_PATTERN = /[。！？!?]/;
    // 最短送 TTS 的字符数（避免太短的片段）
    this.MIN_LEN = 5;
  }

  /**
   * 每次 LLM 流式返回新 token 时调用
   * @param {string} token  新增的文字片段
   */
  onToken(token) {
    this.textBuffer += token;

    // 遇到句末标点且长度够，立即送 TTS
    if (this.FLUSH_PATTERN.test(this.textBuffer) &&
        this.textBuffer.trim().length >= this.MIN_LEN) {
      this.tts.speak(this.textBuffer.trim());
      this.textBuffer = '';
    }
  }

  /**
   * LLM 输出结束时调用，清空剩余缓冲
   */
  onEnd() {
    if (this.textBuffer.trim().length >= 2) {
      this.tts.speak(this.textBuffer.trim());
    }
    this.textBuffer = '';
  }
}


// ── 使用示例 ─────────────────────────────────────────────────────────────────
/*
const tts = new TTSClient('ws://localhost:8001/ws/tts', 44100);
const streamer = new LLMStreamToTTS(tts);

// 模拟 LLM SSE 流式输出
async function simulateLLM() {
  const chunks = ["你好，", "我是你的", "AI助手。", "今天天气不错，", "你有什么问题吗？"];
  for (const chunk of chunks) {
    streamer.onToken(chunk);
    await new Promise(r => setTimeout(r, 100));  // 模拟 token 延迟
  }
  streamer.onEnd();
}

document.getElementById('start-btn').onclick = () => simulateLLM();
document.getElementById('stop-btn').onclick = () => tts.stop();
*/
