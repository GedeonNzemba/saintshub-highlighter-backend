"""
WhisperX Service for Speech-to-Text with Accurate Word-Level Timestamps
Uses wav2vec2-based phoneme forced alignment for industry-standard accuracy

CHUNKED PROCESSING FOR UNLIMITED AUDIO LENGTH:
- Audio is split into chunks (default 10 minutes each)
- Each chunk is processed independently (constant memory usage)
- Results are merged with correct timestamps
- Works with 1-5+ hour audio files without memory issues

GPU MEMORY PROTECTION:
- Uses torch.cuda.set_per_process_memory_fraction() to limit GPU memory
- Prevents system freeze when GPU runs out of memory
- Gracefully handles OOM errors instead of crashing the system

This approach ensures GPU memory stays constant regardless of audio length.
"""

import os
import sys
import json
import tempfile
import subprocess
from typing import Optional, Dict, List
from dataclasses import dataclass, asdict, field
import gc
import torch
import numpy as np

# Import whisperx
import whisperx

# ============================================================
# CONFIGURATION
# ============================================================

# Chunk duration in seconds (10 minutes = good balance of speed and memory)
CHUNK_DURATION = 600  # 10 minutes

# Overlap between chunks to avoid cutting words (30 seconds)
CHUNK_OVERLAP = 30

# Batch size for processing (higher = faster but more memory)
# For 4GB VRAM (RTX 3050), batch_size=8 is safer than 16
DEFAULT_BATCH_SIZE = 8

# GPU Memory fraction limit (0.85 = use at most 85% of GPU memory)
# This prevents the system from freezing when GPU memory is exhausted
# Lower this value if you still experience freezes
GPU_MEMORY_FRACTION = 0.85

# Progress file path (set via CLI for real-time tracking)
PROGRESS_FILE = None

# ============================================================
# GPU MEMORY PROTECTION
# ============================================================

def setup_gpu_memory_limit():
    """
    Set up GPU memory limit to prevent system freeze.
    
    When GPU memory is fully exhausted, Windows can freeze completely.
    By limiting PyTorch to use only a fraction of GPU memory, we ensure
    there's always some headroom and OOM errors are raised gracefully
    instead of freezing the system.
    """
    if torch.cuda.is_available():
        try:
            # Limit GPU memory to prevent system freeze
            # This makes PyTorch throw OOM error instead of freezing
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, device=0)
            
            # Also set memory allocation config for better handling
            # max_split_size_mb helps prevent fragmentation
            os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
            
            # Get GPU info
            gpu_name = torch.cuda.get_device_name(0)
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            usable_memory = total_memory * GPU_MEMORY_FRACTION
            
            print(f"GPU Memory Protection Enabled:", file=sys.stderr)
            print(f"  GPU: {gpu_name}", file=sys.stderr)
            print(f"  Total Memory: {total_memory:.1f}GB", file=sys.stderr)
            print(f"  Memory Limit: {GPU_MEMORY_FRACTION*100:.0f}% ({usable_memory:.1f}GB)", file=sys.stderr)
            print(f"  This prevents system freeze on OOM", file=sys.stderr)
            
        except Exception as e:
            print(f"Warning: Could not set GPU memory limit: {e}", file=sys.stderr)

# Apply GPU memory limit immediately when module loads
setup_gpu_memory_limit()

# ============================================================
# PROGRESS TRACKING
# ============================================================

def update_progress(stage: str, progress: int, message: str, details: dict = None):
    """
    Update progress file for real-time tracking
    
    Args:
        stage: Current stage (loading, transcribing, aligning, merging)
        progress: Progress percentage (0-100)
        message: Human-readable status message
        details: Additional details dict
    """
    global PROGRESS_FILE
    
    if PROGRESS_FILE:
        try:
            progress_data = {
                'stage': stage,
                'progress': progress,
                'message': message,
                'details': details or {},
                'timestamp': __import__('time').time()
            }
            with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f)
        except:
            pass  # Don't fail if progress file can't be written
    
    # Also print to stderr for console logging
    print(f"[{progress:3d}%] {message}", file=sys.stderr)

# ============================================================
# GPU MEMORY UTILITIES
# ============================================================

def clear_gpu_memory():
    """Aggressively clear GPU memory"""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def get_gpu_memory_info():
    """Get GPU memory usage info"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return {
            'allocated_gb': round(allocated, 2),
            'reserved_gb': round(reserved, 2),
            'total_gb': round(total, 2),
            'free_gb': round(total - reserved, 2)
        }
    return None

# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class WordTimestamp:
    """Represents a word with timing information from forced alignment"""
    word: str
    start: float
    end: float
    probability: float

@dataclass
class TranscriptionSegment:
    """Represents a transcription segment"""
    id: int
    start: float
    end: float
    text: str
    words: List[WordTimestamp] = field(default_factory=list)

@dataclass
class TranscriptionResult:
    """Complete transcription result with forced alignment"""
    text: str
    language: str
    language_probability: float
    duration: float
    segments: List[TranscriptionSegment]
    all_words: List[WordTimestamp]

# ============================================================
# AUDIO CHUNKING UTILITIES
# ============================================================

def get_audio_duration(audio_path: str) -> float:
    """Get audio duration using ffprobe"""
    try:
        result = subprocess.run([
            'ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', audio_path
        ], capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except:
        # Fallback: load with whisperx and calculate
        audio = whisperx.load_audio(audio_path)
        duration = len(audio) / 16000
        del audio
        return duration

def extract_audio_chunk(audio_path: str, start_time: float, duration: float, output_path: str) -> bool:
    """Extract a chunk of audio using ffmpeg"""
    try:
        subprocess.run([
            'ffmpeg', '-y', '-i', audio_path,
            '-ss', str(start_time),
            '-t', str(duration),
            '-ar', '16000',  # WhisperX sample rate
            '-ac', '1',      # Mono
            '-c:a', 'pcm_s16le',  # PCM format
            output_path
        ], capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg error: {e.stderr.decode() if e.stderr else 'Unknown error'}", file=sys.stderr)
        return False

def calculate_chunks(total_duration: float, chunk_duration: float = CHUNK_DURATION, overlap: float = CHUNK_OVERLAP) -> List[Dict]:
    """
    Calculate chunk boundaries with overlap
    
    Returns list of {start, end, duration, is_first, is_last}
    """
    chunks = []
    current_start = 0
    chunk_index = 0
    
    while current_start < total_duration:
        chunk_end = min(current_start + chunk_duration, total_duration)
        actual_duration = chunk_end - current_start
        
        chunks.append({
            'index': chunk_index,
            'start': current_start,
            'end': chunk_end,
            'duration': actual_duration,
            'is_first': chunk_index == 0,
            'is_last': chunk_end >= total_duration
        })
        
        # Move to next chunk, accounting for overlap
        current_start = chunk_end - overlap
        if current_start >= total_duration:
            break
        chunk_index += 1
    
    return chunks

def merge_chunk_results(chunk_results: List[Dict], chunks: List[Dict], overlap: float = CHUNK_OVERLAP) -> Dict:
    """
    Merge results from multiple chunks into a single result
    
    Handles overlapping regions by keeping segments from the chunk where they're more centered
    """
    all_segments = []
    all_words = []
    full_text = []
    segment_id = 0
    
    for i, (chunk_result, chunk_info) in enumerate(zip(chunk_results, chunks)):
        chunk_start = chunk_info['start']
        is_first = chunk_info['is_first']
        is_last = chunk_info['is_last']
        
        # Determine the valid time range for this chunk
        # First chunk: keep everything up to (end - overlap/2)
        # Last chunk: keep everything from (overlap/2) onwards
        # Middle chunks: keep from (overlap/2) to (end - overlap/2)
        
        if is_first:
            valid_start = 0
        else:
            valid_start = overlap / 2
        
        if is_last:
            valid_end = chunk_info['duration']
        else:
            valid_end = chunk_info['duration'] - overlap / 2
        
        for segment in chunk_result.get('segments', []):
            seg_start = segment.get('start', 0)
            seg_end = segment.get('end', 0)
            
            # Skip segments outside the valid range
            if seg_end < valid_start or seg_start > valid_end:
                continue
            
            # Adjust timestamps to global time
            global_start = chunk_start + seg_start
            global_end = chunk_start + seg_end
            
            # Process words
            words = []
            if 'words' in segment:
                for word_data in segment['words']:
                    word_start = word_data.get('start')
                    word_end = word_data.get('end')
                    
                    if word_start is None or word_end is None:
                        continue
                    
                    # Skip words outside valid range
                    if word_end < valid_start or word_start > valid_end:
                        continue
                    
                    word = WordTimestamp(
                        word=word_data.get('word', '').strip(),
                        start=round(chunk_start + word_start, 3),
                        end=round(chunk_start + word_end, 3),
                        probability=round(word_data.get('score', 1.0), 3)
                    )
                    words.append(word)
                    all_words.append(word)
            
            segment_obj = TranscriptionSegment(
                id=segment_id,
                start=round(global_start, 3),
                end=round(global_end, 3),
                text=segment.get('text', '').strip(),
                words=words
            )
            
            all_segments.append(segment_obj)
            if segment_obj.text:
                full_text.append(segment_obj.text)
            segment_id += 1
    
    return {
        'segments': all_segments,
        'all_words': all_words,
        'text': ' '.join(full_text)
    }

# ============================================================
# WHISPERX SERVICE
# ============================================================

class WhisperXService:
    """
    WhisperX transcription service with chunked processing
    
    Processes audio in chunks to maintain constant memory usage
    regardless of audio length (supports 1-5+ hour files)
    """
    
    def __init__(
        self,
        model_size: str = "large-v2",
        device: str = None,
        compute_type: str = "float16",
        batch_size: int = DEFAULT_BATCH_SIZE,
        chunk_duration: int = CHUNK_DURATION
    ):
        """
        Initialize WhisperX model
        
        Args:
            model_size: Model size (tiny, base, small, medium, large-v2, large-v3)
            device: Device to run on (auto-detect if None)
            compute_type: Computation type (float16 for GPU, int8 for CPU)
            batch_size: Batch size for processing
            chunk_duration: Duration of each chunk in seconds
        """
        # Clear any existing GPU memory first
        clear_gpu_memory()
        
        # Auto-detect GPU
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.device = device
        self.model_size = model_size
        self.compute_type = compute_type
        self.batch_size = batch_size
        self.chunk_duration = chunk_duration
        
        print(f"=" * 60, file=sys.stderr)
        print(f"WhisperX Service - Chunked Processing", file=sys.stderr)
        print(f"=" * 60, file=sys.stderr)
        print(f"Device: {device.upper()}", file=sys.stderr)
        if device == "cuda":
            gpu_info = get_gpu_memory_info()
            print(f"GPU: {torch.cuda.get_device_name(0)}", file=sys.stderr)
            print(f"GPU Memory: {gpu_info['total_gb']:.1f}GB total", file=sys.stderr)
        print(f"Model: {model_size}", file=sys.stderr)
        print(f"Compute Type: {compute_type}", file=sys.stderr)
        print(f"Batch Size: {batch_size}", file=sys.stderr)
        print(f"Chunk Duration: {chunk_duration}s ({chunk_duration//60} min)", file=sys.stderr)
        print(f"=" * 60, file=sys.stderr)
        
        update_progress('loading', 5, 'Loading WhisperX model...', {
            'model': model_size,
            'device': device,
            'compute_type': compute_type
        })
        
        # Load ASR model
        self.model = whisperx.load_model(
            model_size,
            device,
            compute_type=compute_type,
        )
        
        # Alignment model (loaded per-language)
        self.align_model = None
        self.align_metadata = None
        self.current_align_language = None
        
        if device == "cuda":
            gpu_info = get_gpu_memory_info()
            print(f"Model loaded. GPU: {gpu_info['allocated_gb']:.1f}GB used", file=sys.stderr)
        
        update_progress('loading', 10, 'WhisperX model loaded successfully!', {
            'gpu_used': gpu_info['allocated_gb'] if device == "cuda" else 0
        })
    
    def _load_alignment_model(self, language_code: str):
        """Load alignment model for specific language"""
        if self.current_align_language != language_code:
            # Free previous model
            if self.align_model is not None:
                del self.align_model
                self.align_model = None
                clear_gpu_memory()
            
            try:
                print(f"Loading alignment model for: {language_code}", file=sys.stderr)
                self.align_model, self.align_metadata = whisperx.load_align_model(
                    language_code=language_code,
                    device=self.device
                )
                self.current_align_language = language_code
            except Exception as e:
                print(f"Warning: Could not load alignment model: {e}", file=sys.stderr)
                self.align_model = None
    
    def _process_chunk(self, audio_path: str, language: Optional[str] = None, retry_batch_size: int = None) -> Dict:
        """
        Process a single audio chunk with OOM recovery
        
        If GPU runs out of memory, automatically retries with smaller batch size.
        
        Returns raw whisperx result dict
        """
        batch_size = retry_batch_size or self.batch_size
        
        try:
            # Load audio
            audio = whisperx.load_audio(audio_path)
            
            # Transcribe
            result = self.model.transcribe(
                audio,
                batch_size=batch_size,
                language=language
            )
            
            detected_language = result.get("language", language or "en")
            
            # Align
            self._load_alignment_model(detected_language)
            
            if self.align_model is not None:
                try:
                    result = whisperx.align(
                        result["segments"],
                        self.align_model,
                        self.align_metadata,
                        audio,
                        self.device,
                        return_char_alignments=False
                    )
                except Exception as e:
                    print(f"Alignment error: {e}", file=sys.stderr)
            
            # Clear audio from memory
            del audio
            clear_gpu_memory()
            
            return {
                'segments': result.get('segments', []),
                'language': detected_language
            }
            
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            error_msg = str(e).lower()
            if 'out of memory' in error_msg or 'cuda' in error_msg:
                # Clear GPU memory
                clear_gpu_memory()
                
                # Retry with smaller batch size if possible
                if batch_size > 4:
                    new_batch_size = max(4, batch_size // 2)
                    print(f"GPU OOM error! Retrying with batch_size={new_batch_size}...", file=sys.stderr)
                    update_progress('recovering', 0, f'OOM error, retrying with batch_size={new_batch_size}')
                    return self._process_chunk(audio_path, language, retry_batch_size=new_batch_size)
                else:
                    # Can't reduce further
                    raise RuntimeError(
                        f"GPU out of memory even with batch_size=4. "
                        f"Your GPU ({torch.cuda.get_device_name(0)}) may not have enough memory. "
                        f"Try using CPU mode instead (--device cpu)"
                    )
            else:
                raise
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """
        Transcribe audio file with chunked processing
        
        Splits long audio into chunks, processes each independently,
        then merges results. Memory usage stays constant regardless
        of total audio length.
        
        Args:
            audio_path: Path to audio file
            language: Language code or None for auto-detection
            
        Returns:
            TranscriptionResult with accurate word timestamps
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Get total duration
        update_progress('analyzing', 12, 'Analyzing audio file...')
        total_duration = get_audio_duration(audio_path)
        
        print(f"=" * 60, file=sys.stderr)
        print(f"Transcribing: {os.path.basename(audio_path)}", file=sys.stderr)
        print(f"Total Duration: {total_duration:.1f}s ({total_duration/60:.1f} min)", file=sys.stderr)
        print(f"Language: {language or 'auto-detect'}", file=sys.stderr)
        print(f"=" * 60, file=sys.stderr)
        
        update_progress('analyzing', 15, f'Audio: {total_duration/60:.1f} minutes', {
            'duration_seconds': total_duration,
            'duration_minutes': round(total_duration/60, 1)
        })
        
        # Check if chunking is needed
        if total_duration <= self.chunk_duration + CHUNK_OVERLAP:
            # Short audio - process directly
            update_progress('transcribing', 20, 'Processing audio (single chunk)...')
            result = self._process_chunk(audio_path, language)
            
            update_progress('processing', 80, 'Processing results...')
            
            # Convert to final format
            segments = []
            all_words = []
            full_text = []
            
            for i, seg in enumerate(result['segments']):
                words = []
                if 'words' in seg:
                    for w in seg['words']:
                        if w.get('start') is not None and w.get('end') is not None:
                            word = WordTimestamp(
                                word=w.get('word', '').strip(),
                                start=round(w['start'], 3),
                                end=round(w['end'], 3),
                                probability=round(w.get('score', 1.0), 3)
                            )
                            words.append(word)
                            all_words.append(word)
                
                segment = TranscriptionSegment(
                    id=i,
                    start=round(seg.get('start', 0), 3),
                    end=round(seg.get('end', 0), 3),
                    text=seg.get('text', '').strip(),
                    words=words
                )
                segments.append(segment)
                if segment.text:
                    full_text.append(segment.text)
            
            update_progress('complete', 100, f'Complete! {len(all_words)} words transcribed', {
                'segments': len(segments),
                'words': len(all_words)
            })
            
            return TranscriptionResult(
                text=' '.join(full_text),
                language=result['language'],
                language_probability=1.0,
                duration=round(total_duration, 3),
                segments=segments,
                all_words=all_words
            )
        
        # Long audio - use chunked processing
        chunks = calculate_chunks(total_duration, self.chunk_duration, CHUNK_OVERLAP)
        num_chunks = len(chunks)
        
        update_progress('chunking', 18, f'Splitting into {num_chunks} chunks ({self.chunk_duration//60} min each)', {
            'total_chunks': num_chunks,
            'chunk_duration': self.chunk_duration
        })
        
        chunk_results = []
        detected_language = language
        
        # Progress calculation: 18% done, 80% for chunks, 2% for merging
        # Each chunk gets (80 / num_chunks)% of progress
        chunk_progress_share = 75 / num_chunks
        
        # Create temp directory for chunks
        with tempfile.TemporaryDirectory() as temp_dir:
            for chunk in chunks:
                chunk_num = chunk['index'] + 1
                chunk_path = os.path.join(temp_dir, f"chunk_{chunk['index']}.wav")
                
                # Calculate progress for this chunk
                base_progress = 18 + (chunk['index'] * chunk_progress_share)
                
                update_progress('transcribing', int(base_progress), 
                    f"Chunk {chunk_num}/{num_chunks}: Extracting audio...",
                    {
                        'chunk': chunk_num,
                        'total_chunks': num_chunks,
                        'time_range': f"{chunk['start']/60:.1f}-{chunk['end']/60:.1f} min"
                    }
                )
                
                # Extract chunk
                if not extract_audio_chunk(audio_path, chunk['start'], chunk['duration'], chunk_path):
                    print(f"Failed to extract chunk {chunk['index']}", file=sys.stderr)
                    chunk_results.append({'segments': [], 'language': detected_language or 'en'})
                    continue
                
                # Process chunk
                try:
                    update_progress('transcribing', int(base_progress + chunk_progress_share * 0.3),
                        f"Chunk {chunk_num}/{num_chunks}: Transcribing ({chunk['start']/60:.1f}-{chunk['end']/60:.1f} min)...",
                        {
                            'chunk': chunk_num,
                            'total_chunks': num_chunks,
                            'stage': 'transcribing'
                        }
                    )
                    
                    result = self._process_chunk(chunk_path, detected_language)
                    chunk_results.append(result)
                    
                    # Use detected language for subsequent chunks
                    if detected_language is None:
                        detected_language = result['language']
                        print(f"Detected language: {detected_language}", file=sys.stderr)
                    
                    seg_count = len(result.get('segments', []))
                    
                    update_progress('transcribing', int(base_progress + chunk_progress_share),
                        f"Chunk {chunk_num}/{num_chunks}: Done ({seg_count} segments)",
                        {
                            'chunk': chunk_num,
                            'total_chunks': num_chunks,
                            'segments_in_chunk': seg_count
                        }
                    )
                    
                    if self.device == "cuda":
                        gpu_info = get_gpu_memory_info()
                        print(f"GPU Memory: {gpu_info['allocated_gb']:.1f}GB / {gpu_info['total_gb']:.1f}GB", file=sys.stderr)
                    
                except Exception as e:
                    print(f"Error processing chunk {chunk['index']}: {e}", file=sys.stderr)
                    import traceback
                    traceback.print_exc(file=sys.stderr)
                    chunk_results.append({'segments': [], 'language': detected_language or 'en'})
                
                # Clean up chunk file immediately
                try:
                    os.remove(chunk_path)
                except:
                    pass
        
        # Merge results
        update_progress('merging', 95, f'Merging {len(chunk_results)} chunks...')
        merged = merge_chunk_results(chunk_results, chunks, CHUNK_OVERLAP)
        
        result = TranscriptionResult(
            text=merged['text'],
            language=detected_language or 'en',
            language_probability=1.0,
            duration=round(total_duration, 3),
            segments=merged['segments'],
            all_words=merged['all_words']
        )
        
        update_progress('complete', 100, 
            f'Complete! {len(result.all_words)} words in {len(result.segments)} segments',
            {
                'duration_minutes': round(total_duration/60, 1),
                'segments': len(result.segments),
                'words': len(result.all_words),
                'chunks_processed': len(chunk_results)
            }
        )
        
        print(f"{'='*60}", file=sys.stderr)
        print(f"TRANSCRIPTION COMPLETE!", file=sys.stderr)
        print(f"Total duration: {total_duration/60:.1f} minutes", file=sys.stderr)
        print(f"Total segments: {len(result.segments)}", file=sys.stderr)
        print(f"Total words: {len(result.all_words)}", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)
        
        return result
    
    def detect_language(self, audio_path: str) -> Dict[str, float]:
        """Detect audio language from first 30 seconds"""
        audio = whisperx.load_audio(audio_path)
        # Only use first 30 seconds for detection
        audio = audio[:30 * 16000]
        result = self.model.transcribe(audio, batch_size=self.batch_size)
        del audio
        clear_gpu_memory()
        
        return {
            "language": result.get("language", "unknown"),
            "probability": 1.0
        }

# ============================================================
# CLI
# ============================================================

def convert_to_json(obj):
    """Convert dataclass to JSON-serializable dict"""
    if hasattr(obj, '__dict__'):
        return asdict(obj)
    return obj

def main():
    """CLI interface"""
    import argparse
    global PROGRESS_FILE
    
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    default_compute = "float16" if torch.cuda.is_available() else "int8"
    
    parser = argparse.ArgumentParser(description="WhisperX with Chunked Processing")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--model", default="large-v2", help="Model size")
    parser.add_argument("--device", default=default_device, help="Device (cpu/cuda)")
    parser.add_argument("--compute-type", default=default_compute, help="Compute type")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--chunk-duration", type=int, default=CHUNK_DURATION, help="Chunk duration in seconds")
    parser.add_argument("--language", default=None, help="Language code")
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--progress-file", help="Progress tracking JSON file (updated in real-time)")
    parser.add_argument("--detect-language", action="store_true", help="Only detect language")
    
    args = parser.parse_args()
    
    # Set progress file for real-time tracking
    PROGRESS_FILE = args.progress_file
    
    try:
        clear_gpu_memory()
        
        service = WhisperXService(
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            batch_size=args.batch_size,
            chunk_duration=args.chunk_duration
        )
        
        if args.detect_language:
            result = service.detect_language(args.audio_path)
            result_dict = result
        else:
            result = service.transcribe(args.audio_path, args.language)
            result_dict = convert_to_json(result)
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, ensure_ascii=False, indent=2)
            print(f"Results saved to: {args.output}", file=sys.stderr)
        else:
            print(json.dumps(result_dict, ensure_ascii=False, indent=2))
        
        clear_gpu_memory()
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
