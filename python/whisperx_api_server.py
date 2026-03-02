"""
WhisperX API Server for RunPod/Colab

This Flask server provides HTTP endpoints for WhisperX transcription.
Deploy this to your RunPod or run it in Google Colab.

Endpoints:
- GET  /health              - Health check
- POST /transcribe          - Transcribe audio (file upload)
- POST /transcribe-from-url - Transcribe audio (download from URL) - OPTIMIZED

Usage:
1. Deploy to RunPod or run in Google Colab
2. Set COLAB_WHISPER_URL in your .env to the ngrok/public URL
3. The Node.js backend will call these endpoints

For optimal performance, use /transcribe-from-url which:
- Downloads audio directly on the GPU server (faster network)
- Avoids double network transfer (backend → GPU → backend)
- Reduces processing time by ~20%
"""

import os
import sys
import json
import tempfile
import gc
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import whisperx
import requests
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict
import urllib.parse

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model configuration
MODEL_SIZE = os.environ.get('WHISPER_MODEL', 'large-v3')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
COMPUTE_TYPE = 'float16' if torch.cuda.is_available() else 'int8'
BATCH_SIZE = int(os.environ.get('WHISPER_BATCH_SIZE', '16'))

# Chunk settings for long audio
CHUNK_DURATION = 600  # 10 minutes
CHUNK_OVERLAP = 30    # 30 seconds overlap

# Flask app
app = Flask(__name__)
CORS(app)

# Global model (loaded once)
model = None
align_model = None
align_metadata = None

# =============================================================================
# GPU UTILITIES
# =============================================================================

def clear_gpu_memory():
    """Clear GPU memory"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def get_gpu_info():
    """Get GPU memory info"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return {
            'gpu_name': torch.cuda.get_device_name(0),
            'allocated_gb': round(allocated, 2),
            'reserved_gb': round(reserved, 2),
            'total_gb': round(total, 2),
            'free_gb': round(total - reserved, 2)
        }
    return {'gpu_name': 'CPU', 'total_gb': 0}

# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model():
    """Load WhisperX model (called once on startup)"""
    global model
    
    if model is not None:
        return model
    
    print(f"Loading WhisperX model: {MODEL_SIZE}")
    print(f"Device: {DEVICE}, Compute type: {COMPUTE_TYPE}")
    
    model = whisperx.load_model(
        MODEL_SIZE,
        DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=os.environ.get('HF_HOME', None)
    )
    
    print(f"✅ Model loaded successfully")
    return model

def load_align_model(language_code):
    """Load alignment model for specific language"""
    global align_model, align_metadata
    
    print(f"Loading alignment model for: {language_code}")
    align_model, align_metadata = whisperx.load_align_model(
        language_code=language_code,
        device=DEVICE
    )
    return align_model, align_metadata

# =============================================================================
# TRANSCRIPTION LOGIC
# =============================================================================

@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    duration: float
    segments: List[Dict]
    all_words: List[Dict]

def transcribe_audio(audio_path: str, language: Optional[str] = None) -> TranscriptionResult:
    """
    Transcribe audio file using WhisperX with forced alignment
    
    Returns:
        TranscriptionResult with segments and word-level timestamps
    """
    global model, align_model, align_metadata
    
    # Ensure model is loaded
    if model is None:
        load_model()
    
    start_time = time.time()
    
    # Load audio
    print(f"Loading audio: {audio_path}")
    audio = whisperx.load_audio(audio_path)
    duration = len(audio) / 16000  # 16kHz sample rate
    print(f"Audio duration: {duration/60:.1f} minutes")
    
    # Transcribe
    print("Transcribing...")
    result = model.transcribe(
        audio,
        batch_size=BATCH_SIZE,
        language=language
    )
    
    detected_language = result.get('language', language or 'en')
    print(f"Detected language: {detected_language}")
    
    # Load alignment model if needed
    load_align_model(detected_language)
    
    # Align (get word-level timestamps)
    print("Aligning words...")
    result = whisperx.align(
        result['segments'],
        align_model,
        align_metadata,
        audio,
        DEVICE,
        return_char_alignments=False
    )
    
    # Extract all words with timestamps
    all_words = []
    for segment in result['segments']:
        if 'words' in segment:
            for word in segment['words']:
                if 'start' in word and 'end' in word:
                    all_words.append({
                        'word': word.get('word', ''),
                        'start': round(word['start'], 3),
                        'end': round(word['end'], 3),
                        'score': round(word.get('score', 1.0), 3)
                    })
    
    # Clean segments
    segments = []
    for seg in result['segments']:
        segments.append({
            'text': seg.get('text', '').strip(),
            'start': round(seg.get('start', 0), 3),
            'end': round(seg.get('end', 0), 3),
            'words': len(seg.get('words', []))
        })
    
    elapsed = time.time() - start_time
    print(f"✅ Transcription complete in {elapsed:.1f}s")
    print(f"   Segments: {len(segments)}, Words: {len(all_words)}")
    
    # Cleanup
    del audio
    clear_gpu_memory()
    
    return TranscriptionResult(
        text=' '.join(s['text'] for s in segments),
        language=detected_language,
        language_probability=1.0,
        duration=round(duration, 3),
        segments=segments,
        all_words=all_words
    )

# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    gpu_info = get_gpu_info()
    
    return jsonify({
        'status': 'healthy',
        'model': MODEL_SIZE,
        'device': DEVICE,
        'model_loaded': model is not None,
        'gpu': gpu_info,
        'version': '2.0.0',
        'endpoints': ['/health', '/transcribe', '/transcribe-from-url']
    })

@app.route('/transcribe', methods=['POST'])
def transcribe():
    """
    Transcribe audio file (uploaded via multipart/form-data)
    
    Request:
        - audio: Audio file (multipart)
        - language: Optional language code (form field)
    
    Response:
        - all_words: List of words with timestamps
        - segments: List of transcript segments
        - duration: Audio duration in seconds
        - language: Detected/specified language
    """
    try:
        # Check for audio file
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        audio_file = request.files['audio']
        language = request.form.get('language', None)
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name
        
        try:
            # Transcribe
            result = transcribe_audio(tmp_path, language)
            
            return jsonify({
                'success': True,
                'all_words': result.all_words,
                'segments': result.segments,
                'duration': result.duration,
                'language': result.language,
                'text': result.text
            })
            
        finally:
            # Cleanup temp file
            try:
                os.unlink(tmp_path)
            except:
                pass
    
    except Exception as e:
        print(f"Error in /transcribe: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': str(e)}), 500

@app.route('/transcribe-from-url', methods=['POST'])
def transcribe_from_url():
    """
    Transcribe audio from URL (downloads directly on GPU server)
    
    This is FASTER than /transcribe because:
    1. GPU server downloads directly from R2/CDN (fast connection)
    2. Avoids double transfer (backend → GPU → backend)
    3. Supports m4a/mp3/wav without client-side conversion
    
    Request (JSON):
        - audio_url: URL to download audio from
        - language: Optional language code
    
    Response:
        - all_words: List of words with timestamps
        - segments: List of transcript segments
        - duration: Audio duration in seconds
        - language: Detected/specified language
    """
    try:
        data = request.get_json()
        
        if not data or 'audio_url' not in data:
            return jsonify({'error': 'No audio_url provided'}), 400
        
        audio_url = data['audio_url']
        language = data.get('language', None)
        
        print(f"[URL Mode] Downloading from: {audio_url}")
        
        # Parse URL to get filename
        parsed = urllib.parse.urlparse(audio_url)
        filename = os.path.basename(urllib.parse.unquote(parsed.path))
        ext = os.path.splitext(filename)[1] or '.m4a'
        
        # Download to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            
            print(f"[URL Mode] Downloading to: {tmp_path}")
            start_download = time.time()
            
            # Stream download
            response = requests.get(audio_url, stream=True, timeout=300)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp.write(chunk)
                    downloaded += len(chunk)
            
            download_time = time.time() - start_download
            print(f"[URL Mode] Downloaded {downloaded/1024/1024:.1f}MB in {download_time:.1f}s")
        
        try:
            # Transcribe (WhisperX handles m4a/mp3 via ffmpeg internally)
            result = transcribe_audio(tmp_path, language)
            
            return jsonify({
                'success': True,
                'all_words': result.all_words,
                'segments': result.segments,
                'duration': result.duration,
                'language': result.language,
                'text': result.text,
                'download_time': round(download_time, 2)
            })
            
        finally:
            # Cleanup temp file
            try:
                os.unlink(tmp_path)
            except:
                pass
    
    except requests.exceptions.RequestException as e:
        print(f"[URL Mode] Download error: {e}", file=sys.stderr)
        return jsonify({'error': f'Failed to download audio: {str(e)}'}), 400
    
    except Exception as e:
        print(f"Error in /transcribe-from-url: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({'error': str(e)}), 500

# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("WhisperX API Server")
    print("=" * 60)
    print(f"Model: {MODEL_SIZE}")
    print(f"Device: {DEVICE}")
    print(f"Compute Type: {COMPUTE_TYPE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print("=" * 60)
    
    # Pre-load model on startup
    load_model()
    
    # Get GPU info
    gpu_info = get_gpu_info()
    print(f"GPU: {gpu_info.get('gpu_name', 'N/A')}")
    print(f"VRAM: {gpu_info.get('total_gb', 0):.1f}GB")
    print("=" * 60)
    
    # Start server
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting server on port {port}...")
    app.run(host='0.0.0.0', port=port, threaded=True)
