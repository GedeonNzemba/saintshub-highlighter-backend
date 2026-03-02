#!/bin/bash
# RunPod WhisperX Server Setup Script
# Run this on your RunPod: bash setup_runpod.sh

echo "Installing dependencies..."
pip install flask flask-cors requests

echo "Creating whisperx_api_server.py..."
cat > /workspace/whisperx_api_server.py << 'EOF'
import os, sys, json, tempfile, gc, time
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch, whisperx, requests as req
from dataclasses import dataclass
from typing import Optional, List, Dict
import urllib.parse

MODEL_SIZE = os.environ.get('WHISPER_MODEL', 'large-v3')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMPUTE_TYPE = 'float16' if torch.cuda.is_available() else 'int8'
BATCH_SIZE = int(os.environ.get('WHISPER_BATCH_SIZE', '16'))

app = Flask(__name__)
CORS(app)
model = None
align_model = None
align_metadata = None

def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def get_gpu_info():
    if torch.cuda.is_available():
        return {'gpu_name': torch.cuda.get_device_name(0), 'total_gb': round(torch.cuda.get_device_properties(0).total_memory/1024**3,2)}
    return {'gpu_name': 'CPU', 'total_gb': 0}

def load_model():
    global model
    if model: return model
    print(f"Loading WhisperX: {MODEL_SIZE} on {DEVICE}")
    model = whisperx.load_model(MODEL_SIZE, DEVICE, compute_type=COMPUTE_TYPE)
    print("Model loaded")
    return model

def load_align(lang):
    global align_model, align_metadata
    print(f"Loading alignment for: {lang}")
    align_model, align_metadata = whisperx.load_align_model(language_code=lang, device=DEVICE)

@dataclass
class Result:
    text: str
    language: str
    duration: float
    segments: List[Dict]
    all_words: List[Dict]

def transcribe(audio_path, language=None):
    global model, align_model, align_metadata
    if not model: load_model()
    t0 = time.time()
    audio = whisperx.load_audio(audio_path)
    duration = len(audio)/16000
    print(f"Duration: {duration/60:.1f}min")
    result = model.transcribe(audio, batch_size=BATCH_SIZE, language=language)
    lang = result.get('language', language or 'en')
    load_align(lang)
    result = whisperx.align(result['segments'], align_model, align_metadata, audio, DEVICE, return_char_alignments=False)
    words = []
    for seg in result['segments']:
        for w in seg.get('words', []):
            if 'start' in w and 'end' in w:
                words.append({'word': w.get('word',''), 'start': round(w['start'],3), 'end': round(w['end'],3), 'score': round(w.get('score',1),3)})
    segs = [{'text': s.get('text','').strip(), 'start': round(s.get('start',0),3), 'end': round(s.get('end',0),3)} for s in result['segments']]
    print(f"Done in {time.time()-t0:.1f}s - {len(words)} words")
    del audio
    clear_gpu()
    return Result(' '.join(s['text'] for s in segs), lang, round(duration,3), segs, words)

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model': MODEL_SIZE, 'device': DEVICE, 'gpu': get_gpu_info(), 'endpoints': ['/health', '/transcribe', '/transcribe-from-url']})

@app.route('/transcribe', methods=['POST'])
def do_transcribe():
    try:
        if 'audio' not in request.files: return jsonify({'error': 'No audio'}), 400
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as f:
            request.files['audio'].save(f.name)
            path = f.name
        try:
            r = transcribe(path, request.form.get('language'))
            return jsonify({'success': True, 'all_words': r.all_words, 'segments': r.segments, 'duration': r.duration, 'language': r.language, 'text': r.text})
        finally:
            try: os.unlink(path)
            except: pass
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/transcribe-from-url', methods=['POST'])
def do_transcribe_url():
    try:
        data = request.get_json()
        if not data or 'audio_url' not in data: return jsonify({'error': 'No audio_url'}), 400
        url = data['audio_url']
        lang = data.get('language')
        print(f"[URL] Downloading: {url}")
        ext = os.path.splitext(urllib.parse.unquote(urllib.parse.urlparse(url).path))[1] or '.m4a'
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
            t0 = time.time()
            resp = req.get(url, stream=True, timeout=300)
            resp.raise_for_status()
            for chunk in resp.iter_content(8192):
                if chunk: f.write(chunk)
            dl_time = time.time() - t0
            print(f"[URL] Downloaded in {dl_time:.1f}s")
            path = f.name
        try:
            r = transcribe(path, lang)
            return jsonify({'success': True, 'all_words': r.all_words, 'segments': r.segments, 'duration': r.duration, 'language': r.language, 'text': r.text, 'download_time': round(dl_time,2)})
        finally:
            try: os.unlink(path)
            except: pass
    except req.exceptions.RequestException as e:
        return jsonify({'error': f'Download failed: {e}'}), 400
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("="*50)
    print("WhisperX API Server v2.0")
    print("="*50)
    load_model()
    info = get_gpu_info()
    print(f"GPU: {info.get('gpu_name')} ({info.get('total_gb')}GB)")
    print("="*50)
    app.run(host='0.0.0.0', port=5000, threaded=True)
EOF

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To start the server, run:"
echo "  python /workspace/whisperx_api_server.py"
echo ""
echo "Then in another terminal, start ngrok:"
echo "  ngrok http 5000"
echo ""
