#!/usr/bin/env python3
"""
WhisperX API Server with ASYNC JOB SUPPORT
Avoids ngrok SSL timeout by returning job_id immediately and polling for results

Deploy to RunPod:
1. Copy this file to /workspace/whisperx_api_server.py
2. Run: python whisperx_api_server.py
3. Start ngrok: ngrok http 5000
"""

import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import sys
import json
import tempfile
import time
import threading
import uuid
import requests
from flask import Flask, request, jsonify
import torch
import whisperx

app = Flask(__name__)

# Global state
model = None
align_model = None
align_metadata = None
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"

# Job storage
jobs = {}
jobs_lock = threading.Lock()

def load_model():
    global model
    if model is None:
        print("Loading WhisperX large-v3 model...")
        model = whisperx.load_model("large-v3", device, compute_type=compute_type)
        print("Model loaded!")
    return model

def get_alignment_model(language):
    global align_model, align_metadata
    print(f"Loading alignment for: {language}")
    align_model, align_metadata = whisperx.load_align_model(
        language_code=language,
        device=device
    )
    return align_model, align_metadata

def process_transcription(job_id, audio_path, language, download_time=None):
    """Background transcription worker"""
    try:
        with jobs_lock:
            jobs[job_id]['status'] = 'transcribing'
        
        start_time = time.time()
        
        # Load model
        mdl = load_model()
        
        # Transcribe
        result = mdl.transcribe(audio_path, language=language, batch_size=16)
        detected_lang = result.get("language", language or "en")
        
        transcribe_time = time.time() - start_time
        print(f"Duration: {transcribe_time/60:.1f}min")
        
        # Align
        with jobs_lock:
            jobs[job_id]['status'] = 'aligning'
        
        align_start = time.time()
        try:
            align_mdl, align_meta = get_alignment_model(detected_lang)
            result = whisperx.align(
                result["segments"],
                align_mdl,
                align_meta,
                audio_path,
                device
            )
        except Exception as e:
            print(f"Alignment failed: {e}")
        
        align_time = time.time() - align_start
        total_time = time.time() - start_time
        
        # Build response
        all_words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                all_words.append({
                    "word": w.get("word", ""),
                    "start": w.get("start", 0),
                    "end": w.get("end", 0),
                    "probability": w.get("score", 1.0)
                })
        
        print(f"Done in {total_time:.1f}s - {len(all_words)} words")
        
        response = {
            "segments": result.get("segments", []),
            "all_words": all_words,
            "language": detected_lang,
            "transcribe_time": round(transcribe_time, 2),
            "align_time": round(align_time, 2),
            "total_time": round(total_time, 2)
        }
        
        if download_time:
            response["download_time"] = download_time
        
        with jobs_lock:
            jobs[job_id]['status'] = 'complete'
            jobs[job_id]['result'] = response
        
        # Cleanup temp file
        try:
            os.unlink(audio_path)
        except:
            pass
            
    except Exception as e:
        print(f"Job {job_id} failed: {e}")
        with jobs_lock:
            jobs[job_id]['status'] = 'failed'
            jobs[job_id]['error'] = str(e)

@app.route('/health', methods=['GET'])
def health():
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        }
    
    return jsonify({
        "status": "healthy",
        "device": device,
        "model": "large-v3",
        "gpu": gpu_info,
        "endpoints": ["/health", "/transcribe", "/transcribe-from-url", "/job"],
        "async_mode": True
    })

@app.route('/transcribe-from-url', methods=['POST'])
def transcribe_from_url():
    """Start async transcription from URL"""
    data = request.json
    audio_url = data.get('audio_url')
    language = data.get('language')
    
    if not audio_url:
        return jsonify({"error": "audio_url required"}), 400
    
    # Create job
    job_id = str(uuid.uuid4())[:8]
    with jobs_lock:
        jobs[job_id] = {
            'status': 'downloading',
            'created': time.time(),
            'audio_url': audio_url
        }
    
    # Download audio in background thread
    def download_and_process():
        try:
            print(f"[URL] Downloading: {audio_url}")
            dl_start = time.time()
            
            resp = requests.get(audio_url, timeout=300)
            resp.raise_for_status()
            
            # Save to temp file
            ext = '.m4a' if '.m4a' in audio_url.lower() else '.wav'
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
                f.write(resp.content)
                temp_path = f.name
            
            download_time = round(time.time() - dl_start, 2)
            print(f"[URL] Downloaded in {download_time}s")
            
            # Start transcription
            process_transcription(job_id, temp_path, language, download_time)
            
        except Exception as e:
            print(f"Download failed: {e}")
            with jobs_lock:
                jobs[job_id]['status'] = 'failed'
                jobs[job_id]['error'] = str(e)
    
    # Start background thread
    thread = threading.Thread(target=download_and_process)
    thread.start()
    
    # Return immediately with job_id
    return jsonify({
        "job_id": job_id,
        "status": "downloading",
        "message": "Job started. Poll /job/{job_id} for status."
    })

@app.route('/job/<job_id>', methods=['GET'])
def get_job(job_id):
    """Get job status and result"""
    with jobs_lock:
        if job_id not in jobs:
            return jsonify({"error": "Job not found"}), 404
        
        job = jobs[job_id].copy()
    
    response = {
        "job_id": job_id,
        "status": job['status']
    }
    
    if job['status'] == 'complete':
        response['result'] = job['result']
    elif job['status'] == 'failed':
        response['error'] = job.get('error', 'Unknown error')
    
    return jsonify(response)

@app.route('/transcribe', methods=['POST'])
def transcribe():
    """Sync transcription (for smaller files)"""
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file"}), 400
    
    audio_file = request.files['audio']
    language = request.form.get('language')
    
    # Save uploaded file
    ext = os.path.splitext(audio_file.filename)[1] or '.wav'
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
        audio_file.save(f.name)
        temp_path = f.name
    
    try:
        start_time = time.time()
        mdl = load_model()
        
        result = mdl.transcribe(temp_path, language=language, batch_size=16)
        detected_lang = result.get("language", language or "en")
        
        transcribe_time = time.time() - start_time
        print(f"Duration: {transcribe_time/60:.1f}min")
        
        # Align
        try:
            align_mdl, align_meta = get_alignment_model(detected_lang)
            result = whisperx.align(
                result["segments"],
                align_mdl,
                align_meta,
                temp_path,
                device
            )
        except Exception as e:
            print(f"Alignment failed: {e}")
        
        total_time = time.time() - start_time
        
        all_words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                all_words.append({
                    "word": w.get("word", ""),
                    "start": w.get("start", 0),
                    "end": w.get("end", 0),
                    "probability": w.get("score", 1.0)
                })
        
        print(f"Done in {total_time:.1f}s - {len(all_words)} words")
        
        return jsonify({
            "segments": result.get("segments", []),
            "all_words": all_words,
            "language": detected_lang,
            "duration": round(total_time, 2)
        })
        
    finally:
        try:
            os.unlink(temp_path)
        except:
            pass

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Route not found"}), 404

if __name__ == '__main__':
    print("=" * 60)
    print("WhisperX API Server (ASYNC MODE)")
    print("=" * 60)
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 60)
    print("Endpoints:")
    print("  /health - Server status")
    print("  /transcribe-from-url - Async transcription (returns job_id)")
    print("  /job/<job_id> - Get job status/result")
    print("  /transcribe - Sync transcription (file upload)")
    print("=" * 60)
    
    # Pre-load model
    load_model()
    
    app.run(host='0.0.0.0', port=5000, threaded=True)
