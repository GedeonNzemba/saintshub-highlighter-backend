"""
Generate Sync Data with ORIGINAL TEXT
This script runs WhisperX with GPU, then maps timing to original text.
"""

import json
import sys
import os

# Add backend path
sys.path.insert(0, os.path.dirname(__file__))

def normalize_text(text):
    """Normalize text for comparison"""
    import unicodedata
    text = unicodedata.normalize('NFKD', text)
    return text.lower().strip()

def split_into_paragraphs(text):
    """Split text into paragraphs"""
    import re
    # Split by numbered paragraphs (1, 2, 3...) or double newlines
    paragraphs = re.split(r'\n\s*\d+\s+|\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate sync data with original text")
    parser.add_argument("--audio", required=True, help="Path to audio file")
    parser.add_argument("--text", required=True, help="Path to original text file")
    parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument("--language", default="fr", help="Language code")
    
    args = parser.parse_args()
    
    # Import WhisperX
    print("Loading WhisperX with GPU...")
    import torch
    import whisperx
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    print(f"Device: {device.upper()}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load original text
    print("Reading original text...")
    with open(args.text, 'r', encoding='utf-8') as f:
        original_text = f.read()
    
    original_paragraphs = split_into_paragraphs(original_text)
    print(f"Found {len(original_paragraphs)} paragraphs in original text")
    
    # Transcribe with WhisperX
    print("Transcribing audio with WhisperX...")
    model = whisperx.load_model("large-v2", device, compute_type=compute_type)
    audio = whisperx.load_audio(args.audio)
    result = model.transcribe(audio, batch_size=16 if device == "cuda" else 4, language=args.language)
    
    # Load alignment model
    print("Running forced alignment...")
    model_a, metadata = whisperx.load_align_model(language_code=args.language, device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device)
    
    # Get WhisperX segments
    whisperx_segments = result.get("segments", [])
    print(f"WhisperX found {len(whisperx_segments)} segments")
    
    # Map WhisperX timing to original paragraphs
    print("Mapping timing to ORIGINAL TEXT...")
    segments = []
    
    # Simple sequential mapping - each WhisperX segment maps to a paragraph
    for idx, (wpara, opara) in enumerate(zip(whisperx_segments, original_paragraphs)):
        segments.append({
            "id": idx,
            "text": opara,  # ORIGINAL TEXT
            "start": wpara.get("start"),
            "end": wpara.get("end"),
            "synced": True
        })
    
    # Handle remaining original paragraphs
    for idx, opara in enumerate(original_paragraphs[len(segments):], start=len(segments)):
        segments.append({
            "id": idx,
            "text": opara,
            "start": None,
            "end": None,
            "synced": False
        })
    
    # Generate WebVTT
    webvtt = "WEBVTT\n\n"
    for seg in segments:
        if seg["start"] is not None and seg["end"] is not None:
            start_h = int(seg["start"] // 3600)
            start_m = int((seg["start"] % 3600) // 60)
            start_s = seg["start"] % 60
            end_h = int(seg["end"] // 3600)
            end_m = int((seg["end"] % 3600) // 60)
            end_s = seg["end"] % 60
            
            webvtt += f"{seg['id'] + 1}\n"
            webvtt += f"{start_h:02d}:{start_m:02d}:{start_s:06.3f} --> {end_h:02d}:{end_m:02d}:{end_s:06.3f}\n"
            webvtt += f"{seg['text']}\n\n"
    
    # Create sync data
    sync_data = {
        "language": args.language,
        "segments": segments,
        "webvtt": webvtt,
        "originalText": original_text,
        "stats": {
            "totalSegments": len(segments),
            "syncedSegments": len([s for s in segments if s["synced"]]),
        },
        "createdAt": __import__('datetime').datetime.now().isoformat()
    }
    
    # Save
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(sync_data, f, ensure_ascii=False, indent=2)
    
    print(f"Sync data saved to: {args.output}")
    print(f"Total segments: {len(segments)}")
    print(f"Synced: {sync_data['stats']['syncedSegments']}")

if __name__ == "__main__":
    main()
