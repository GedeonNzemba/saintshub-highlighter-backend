"""
Whisper AI Service for Speech-to-Text with Timestamps
Supports multiple models, languages, and voice activity detection
"""

import os
import sys
import json
from typing import Optional, Dict, List
from dataclasses import dataclass, asdict
from faster_whisper import WhisperModel
import torch
from pathlib import Path

@dataclass
class WordTimestamp:
    """Represents a word with timing information"""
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
    words: List[WordTimestamp]
    avg_logprob: float
    no_speech_prob: float

@dataclass
class TranscriptionResult:
    """Complete transcription result"""
    text: str
    language: str
    language_probability: float
    duration: float
    segments: List[TranscriptionSegment]
    all_words: List[WordTimestamp]

class WhisperService:
    """Whisper AI transcription service"""
    
    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cpu",
        compute_type: str = "int8"
    ):
        """
        Initialize Whisper model
        
        Args:
            model_size: Model size (tiny, base, small, medium, large)
            device: Device to run on (cpu, cuda)
            compute_type: Computation type (int8, float16, float32)
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        
        print(f"Loading Whisper model: {model_size} on {device} with {compute_type}", file=sys.stderr)
        
        # Load model
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=os.path.join(os.path.dirname(__file__), "models")
        )
        
        print("Whisper model loaded successfully", file=sys.stderr)
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        task: str = "transcribe",
        vad_filter: bool = True,
        vad_parameters: Optional[Dict] = None,
        word_timestamps: bool = True,
        initial_prompt: Optional[str] = None
    ) -> TranscriptionResult:
        """
        Transcribe audio file with word-level timestamps
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'en', 'fr') or None for auto-detection
            task: Task type ('transcribe' or 'translate')
            vad_filter: Enable voice activity detection
            vad_parameters: VAD parameters dict
            word_timestamps: Enable word-level timestamps
            initial_prompt: Optional prompt to guide transcription
            
        Returns:
            TranscriptionResult object
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Default VAD parameters
        if vad_parameters is None:
            vad_parameters = {
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "max_speech_duration_s": float("inf"),
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 400,
            }
        
        print(f"Transcribing: {audio_path}", file=sys.stderr)
        print(f"Language: {language or 'auto-detect'}", file=sys.stderr)
        print(f"VAD: {vad_filter}", file=sys.stderr)
        
        # Transcribe
        segments, info = self.model.transcribe(
            audio_path,
            language=language,
            task=task,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt,
        )
        
        # Convert generator to list
        segments = list(segments)
        
        print(f"Detected language: {info.language} ({info.language_probability:.2f})", file=sys.stderr)
        print(f"Duration: {info.duration:.2f}s", file=sys.stderr)
        print(f"Segments: {len(segments)}", file=sys.stderr)
        
        # Process segments
        transcription_segments = []
        all_words = []
        full_text = []
        
        for segment in segments:
            words = []
            
            if hasattr(segment, 'words') and segment.words:
                for word in segment.words:
                    word_timestamp = WordTimestamp(
                        word=word.word.strip(),
                        start=word.start,
                        end=word.end,
                        probability=word.probability
                    )
                    words.append(word_timestamp)
                    all_words.append(word_timestamp)
            
            transcription_segment = TranscriptionSegment(
                id=segment.id,
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                words=words,
                avg_logprob=segment.avg_logprob,
                no_speech_prob=segment.no_speech_prob
            )
            
            transcription_segments.append(transcription_segment)
            full_text.append(segment.text.strip())
        
        result = TranscriptionResult(
            text=" ".join(full_text),
            language=info.language,
            language_probability=info.language_probability,
            duration=info.duration,
            segments=transcription_segments,
            all_words=all_words
        )
        
        print(f"Transcription complete. Total words: {len(all_words)}", file=sys.stderr)
        
        return result
    
    def detect_language(self, audio_path: str) -> Dict[str, float]:
        """
        Detect audio language
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary of language probabilities
        """
        segments, info = self.model.transcribe(
            audio_path,
            language=None,
            word_timestamps=False,
        )
        
        # Consume generator
        list(segments)
        
        return {
            "language": info.language,
            "probability": info.language_probability
        }

def convert_to_json(obj):
    """Convert dataclass to JSON-serializable dict"""
    if hasattr(obj, '__dict__'):
        return asdict(obj)
    return obj

def main():
    """CLI interface for Whisper service"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Whisper Transcription Service")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--model", default="medium", help="Model size")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--compute-type", default="int8", help="Compute type")
    parser.add_argument("--language", default=None, help="Language code (e.g., 'en', 'fr')")
    parser.add_argument("--no-vad", action="store_true", help="Disable VAD")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--detect-language", action="store_true", help="Only detect language")
    
    args = parser.parse_args()
    
    try:
        service = WhisperService(
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type
        )
        
        if args.detect_language:
            result = service.detect_language(args.audio_path)
        else:
            result = service.transcribe(
                audio_path=args.audio_path,
                language=args.language,
                vad_filter=not args.no_vad
            )
        
        # Convert to dict
        result_dict = convert_to_json(result)
        
        # Output
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, ensure_ascii=False, indent=2)
            print(f"Results saved to: {args.output}", file=sys.stderr)
        else:
            print(json.dumps(result_dict, ensure_ascii=False, indent=2))
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
