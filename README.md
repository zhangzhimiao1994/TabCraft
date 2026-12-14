# 弦谱工坊 · TabCraft

上传任意音频文件或完整流行歌曲，通过 **Meta Demucs v4 (`htdemucs_6s`) 6轨 AI 音源分离** 配合 **Spotify Basic Pitch ONNX** 神经网络与 **Librosa DSP** 自动扒谱，即时生成可交互、可试听、可导出的多乐器乐谱。

## 核心功能

- **AI 6轨音源分离（Meta Demucs `htdemucs_6s`）**：
  - 将完整混音自动拆分为 **吉他 (`guitar`)、人声 (`vocals`)、贝斯 (`bass`)、钢琴 (`piano`)、鼓组 (`drums`)、其他 (`other`)** 与合成果冻伴奏 **`纯伴奏` (`accompaniment`)**。
  - **自动滤除鼓声干扰**：使用无鼓/无人声纯伴奏分析节拍与和弦进行，同时针对选定的单一分轨执行 Basic Pitch 音高识别。
  - **工作台零等待重切音轨**：首次分离后的 6 轨音频与单轨识别激活矩阵缓存在任务目录中，支持在工作台一键切换扒吉他/人声/贝斯/钢琴谱，并实时切换监听「当前分轨」或「完整混音」。
- **双引擎智能扒谱**：
  - **AI 神经网络 (Basic Pitch ONNX)**：无需 TensorFlow，原生通过 `onnxruntime` 运行多声部音高与起始时刻识别。
  - **DSP 频谱解析 (Librosa)**：结合 HPSS 谐波/打击乐分离、CQT 频谱峰值提取、泛音抑制与 pYIN 旋律追踪。
  - **混合增强模式**：融合 AI 复调和声与 pYIN 主旋律显著性。
- **五种乐器编排支持**：
  - **吉他 (6弦)**：Standard / Drop D / 降半音 / Open G 调弦，支持智能变调夹（Capo）推荐与 SVG 和弦指法图。
  - **尤克里里 (4弦)**：支持 High-G（Re-entrant 返高音）、Low-G 与 Baritone 调弦。
  - **电贝斯 (4弦)**：自动提取低音声部并适配四弦指板。
  - **卡林巴拇指琴 (17键 C调)**：交互式 17 音键图 + 左右拇指标记。
  - **数字简谱 / 钢琴**：首调简谱 / C调固定调编号记谱。
- **实时把位优化与交互编辑**：
  - 基于 **Viterbi 动态规划** 的指板把位全局优化，最小化换把跨度并优先利用空弦。
  - 点击乐谱任意音符即可单音试听、切换备选弦/品把位或删除误检音符。
- **双轨同步试听与多格式导出**：
  - Web Audio 合成拨弦引擎与原曲/分轨音频双轨混音播放，支持 `0.5x–1.25x` 变速、循环与小节跳转。
  - 支持导出 **MusicXML (`.musicxml`)**、**标准 MIDI (`.mid`)**、**纯文本 ASCII TAB (`.txt`)** 及 **打印/PDF 排版**。

## 本地运行

```bash
git clone https://github.com/zhangzhimiao1994/TabCraft.git
cd TabCraft

# 1. 安装基础依赖
python3 -m pip install fastapi uvicorn python-multipart av numpy scipy librosa onnxruntime mido soundfile soxr pytest httpx
python3 -m pip install --no-deps basic-pitch

# 2. 安装 AI 6轨分轨引擎 (CPU 版 PyTorch + Demucs; 若有 NVIDIA GPU / Apple Silicon 可安装对应 CUDA / MPS 版 PyTorch)
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install demucs

# 3. 启动服务（首次启动会自动在 data/demos/ 生成 4 首示例 WAV 音频）
python3 run.py
```

服务启动后访问 `http://localhost:8000` 即可使用。

## 运行测试

```bash
cd TabCraft
pytest -v
```

## 无 GPU 服务器生产部署（阿里云函数计算 FC GPU 方案）

如果线上主站服务器没有 GPU，可将 **Meta Demucs 6 轨分轨** 拆分到阿里云函数计算 **FC 3.0 GPU**（没人用时自动缩容到 `0`，几乎零待机成本），无 GPU 主站无需安装 `torch` 与 `demucs`。完整图文配置见 [deploy/DEPLOY_ALIYUN_FC.md](deploy/DEPLOY_ALIYUN_FC.md)。

