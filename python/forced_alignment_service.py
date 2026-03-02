"""
Forced Alignment Service using torchaudio
Uses wav2vec2-based phoneme forced alignment for industry-standard accuracy
Based on: https://pytorch.org/audio/stable/tutorials/forced_alignment_for_multilingual_data_tutorial.html
"""

import os
import sys
import json
from typing import Optional, Dict, List
from dataclasses import dataclass, asdict, field

import torch
import torchaudio
from faster_whisper import WhisperModel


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
    words: List[WordTimestamp]


@dataclass
class TranscriptionResult:
    """Complete transcription result with forced alignment"""
    text: str
    language: str
    language_probability: float
    duration: float
    segments: List[TranscriptionSegment]
    all_words: List[WordTimestamp]


# Mapping of language codes to torchaudio alignment models
LANG_TO_MODEL = {
    "en": "WAV2VEC2_ASR_BASE_960H",
    "fr": "VOXPOPULI_ASR_BASE_10K_FR",
    "de": "VOXPOPULI_ASR_BASE_10K_DE",
    "es": "VOXPOPULI_ASR_BASE_10K_ES",
    "it": "VOXPOPULI_ASR_BASE_10K_IT",
}


class ForcedAlignmentService:
    """
    Forced Alignment Service using Whisper for transcription 
    and torchaudio wav2vec2 for accurate word-level timestamps
    """
    
    def __init__(
        self,
        model_size: str = "large-v2",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model_size = model_size
        self.device_str = device
        self.compute_type = compute_type
        self.device = torch.device(device)
        
        print(f"Loading Whisper model: {model_size} on {device} with {compute_type}", file=sys.stderr)
        
        # Load Whisper model for transcription
        self.whisper_model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            download_root=os.path.join(os.path.dirname(__file__), "models")
        )
        
        # Alignment models loaded per-language
        self.align_model = None
        self.align_labels = None
        self.current_lang = None
        
        print("Whisper model loaded successfully", file=sys.stderr)
    
    def _load_alignment_model(self, language: str):
        """Load wav2vec2 alignment model for specific language"""
        if self.current_lang == language:
            return True
            
        # Map language to torchaudio bundle
        bundle_name = LANG_TO_MODEL.get(language)
        
        if bundle_name is None:
            print(f"Warning: No alignment model for language '{language}'. Using Whisper timestamps.", file=sys.stderr)
            self.align_model = None
            self.align_labels = None
            return False
        
        print(f"Loading alignment model for {language}: {bundle_name}", file=sys.stderr)
        
        try:
            bundle = getattr(torchaudio.pipelines, bundle_name)
            self.align_model = bundle.get_model().to(self.device)
            self.align_labels = bundle.get_labels()
            self.current_lang = language
            print(f"Alignment model loaded. Labels: {len(self.align_labels)}", file=sys.stderr)
            return True
        except Exception as e:
            print(f"Error loading alignment model: {e}", file=sys.stderr)
            self.align_model = None
            self.align_labels = None
            return False
    
    def _align_words(self, waveform: torch.Tensor, sample_rate: int, words: List[Dict], language: str) -> List[Dict]:
        """
        Perform forced alignment on word timestamps using wav2vec2
        """
        if not self._load_alignment_model(language):
            return words  # Return original timestamps
        
        # Resample to 16kHz if needed (standard for wav2vec2)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000
        
        # Build transcript from words
        transcript_text = " ".join([w["word"].strip() for w in words])
        
        try:
            # Get emission probabilities from model
            with torch.inference_mode():
                emission, _ = self.align_model(waveform.to(self.device))
                emission = torch.log_softmax(emission, dim=-1)
            
            emission = emission[0].cpu()
            
            # Create token sequence from transcript
            dictionary = {c: i for i, c in enumerate(self.align_labels)}
            
            # Normalize transcript to match model vocabulary
            transcript_upper = transcript_text.upper()
            # Replace any character not in dictionary with space
            transcript_filtered = ""
            for c in transcript_upper:
                if c in dictionary:
                    transcript_filtered += c
                elif c == " ":
                    transcript_filtered += "|"  # Word boundary
                # Skip unknown characters
            
            tokens = [dictionary.get(c, 0) for c in transcript_filtered]
            
            if len(tokens) == 0:
                print("Warning: Empty token sequence after filtering", file=sys.stderr)
                return words
            
            # Build trellis and find alignment path
            trellis = self._get_trellis(emission, tokens)
            path = self._backtrack(trellis, emission, tokens)
            
            if path is None:
                print("Warning: Alignment path not found", file=sys.stderr)
                return words
            
            # Convert frame indices to timestamps
            segments = self._merge_repeats(path, transcript_filtered)
            word_segments = self._merge_to_words(segments)
            
            # Map aligned words back to original word list
            frame_duration = waveform.size(1) / sample_rate / emission.size(0)
            
            aligned_words = []
            word_idx = 0
            
            for ws in word_segments:
                if word_idx >= len(words):
                    break
                    
                start_time = ws["start"] * frame_duration
                end_time = ws["end"] * frame_duration
                
                aligned_words.append({
                    "word": words[word_idx]["word"],
                    "start": round(start_time, 3),
                    "end": round(end_time, 3),
                    "probability": round(ws["score"], 3)
                })
                word_idx += 1
            
            # Add any remaining words with original timestamps
            while word_idx < len(words):
                aligned_words.append(words[word_idx])
                word_idx += 1
            
            return aligned_words
            
        except Exception as e:
            print(f"Alignment error: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc(file=sys.stderr)
            return words
    
    def _get_trellis(self, emission: torch.Tensor, tokens: List[int], blank_id: int = 0) -> torch.Tensor:
        """Build trellis matrix for alignment"""
        num_frame = emission.size(0)
        num_tokens = len(tokens)
        
        trellis = torch.zeros((num_frame, num_tokens))
        trellis[1:, 0] = torch.cumsum(emission[1:, blank_id], 0)
        trellis[0, 1:] = -float("inf")
        trellis[-num_tokens + 1:, 0] = float("inf")
        
        for t in range(num_frame - 1):
            trellis[t + 1, 1:] = torch.maximum(
                trellis[t, 1:] + emission[t, blank_id],
                trellis[t, :-1] + emission[t, tokens[1:]]
            )
        
        return trellis
    
    def _backtrack(self, trellis: torch.Tensor, emission: torch.Tensor, tokens: List[int], blank_id: int = 0):
        """Find optimal alignment path through trellis"""
        t, j = trellis.size(0) - 1, trellis.size(1) - 1
        
        path = [{"token_idx": j, "time_idx": t, "score": emission[t, blank_id].exp().item()}]
        
        while j > 0:
            if t <= 0:
                return None
            
            p_stay = emission[t - 1, blank_id]
            p_change = emission[t - 1, tokens[j]]
            
            stayed = trellis[t - 1, j] + p_stay
            changed = trellis[t - 1, j - 1] + p_change
            
            t -= 1
            if changed > stayed:
                j -= 1
            
            prob = (p_change if changed > stayed else p_stay).exp().item()
            path.append({"token_idx": j, "time_idx": t, "score": prob})
        
        while t > 0:
            prob = emission[t - 1, blank_id].exp().item()
            path.append({"token_idx": j, "time_idx": t - 1, "score": prob})
            t -= 1
        
        return path[::-1]
    
    def _merge_repeats(self, path: List[Dict], transcript: str) -> List[Dict]:
        """Merge repeated tokens into segments"""
        segments = []
        i1, i2 = 0, 0
        
        while i1 < len(path):
            while i2 < len(path) and path[i1]["token_idx"] == path[i2]["token_idx"]:
                i2 += 1
            
            score = sum(path[k]["score"] for k in range(i1, i2)) / (i2 - i1)
            segments.append({
                "label": transcript[path[i1]["token_idx"]] if path[i1]["token_idx"] < len(transcript) else "",
                "start": path[i1]["time_idx"],
                "end": path[i2 - 1]["time_idx"] + 1,
                "score": score
            })
            i1 = i2
        
        return segments
    
    def _merge_to_words(self, segments: List[Dict], separator: str = "|") -> List[Dict]:
        """Merge character segments into words"""
        words = []
        i1, i2 = 0, 0
        
        while i1 < len(segments):
            if i2 >= len(segments) or segments[i2]["label"] == separator:
                if i1 != i2:
                    segs = segments[i1:i2]
                    word = "".join([s["label"] for s in segs])
                    total_length = sum(s["end"] - s["start"] for s in segs)
                    if total_length > 0:
                        score = sum(s["score"] * (s["end"] - s["start"]) for s in segs) / total_length
                    else:
                        score = sum(s["score"] for s in segs) / len(segs) if segs else 0
                    
                    words.append({
                        "word": word,
                        "start": segs[0]["start"],
                        "end": segs[-1]["end"],
                        "score": score
                    })
                i1 = i2 + 1
                i2 = i1
            else:
                i2 += 1
        
        return words
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """
        Transcribe audio file with accurate word-level timestamps
        Uses Whisper for transcription and wav2vec2 for forced alignment
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        print(f"Transcribing: {audio_path}", file=sys.stderr)
        print(f"Language: {language or 'auto-detect'}", file=sys.stderr)
        
        # Transcribe with Whisper
        segments_gen, info = self.whisper_model.transcribe(
            audio_path,
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        
        segments = list(segments_gen)
        detected_language = info.language
        
        print(f"Detected language: {detected_language}", file=sys.stderr)
        print(f"Duration: {info.duration:.2f}s", file=sys.stderr)
        print(f"Segments: {len(segments)}", file=sys.stderr)
        
        # Load audio for forced alignment
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Process segments
        transcription_segments = []
        all_words = []
        full_text = []
        
        for segment in segments:
            # Get Whisper word timestamps
            whisper_words = []
            if hasattr(segment, 'words') and segment.words:
                for w in segment.words:
                    whisper_words.append({
                        "word": w.word.strip(),
                        "start": w.start,
                        "end": w.end,
                        "probability": w.probability
                    })
            
            # Try to improve timestamps with forced alignment
            if whisper_words and len(whisper_words) > 0:
                # Get audio segment
                start_sample = int(segment.start * sample_rate)
                end_sample = int(segment.end * sample_rate)
                segment_waveform = waveform[:, start_sample:end_sample]
                
                if segment_waveform.size(1) > 0:
                    # Align words
                    aligned_words = self._align_words(
                        segment_waveform, 
                        sample_rate, 
                        whisper_words, 
                        detected_language
                    )
                    
                    # Adjust timestamps to absolute (add segment start time)
                    segment_words = []
                    for w in aligned_words:
                        word_ts = WordTimestamp(
                            word=w["word"],
                            start=round(segment.start + w["start"], 3),
                            end=round(segment.start + w["end"], 3),
                            probability=w["probability"]
                        )
                        segment_words.append(word_ts)
                        all_words.append(word_ts)
                else:
                    # Use Whisper timestamps directly
                    segment_words = []
                    for w in whisper_words:
                        word_ts = WordTimestamp(
                            word=w["word"],
                            start=round(w["start"], 3),
                            end=round(w["end"], 3),
                            probability=w["probability"]
                        )
                        segment_words.append(word_ts)
                        all_words.append(word_ts)
            else:
                segment_words = []
            
            transcription_segment = TranscriptionSegment(
                id=segment.id,
                start=round(segment.start, 3),
                end=round(segment.end, 3),
                text=segment.text.strip(),
                words=segment_words
            )
            
            transcription_segments.append(transcription_segment)
            if segment.text.strip():
                full_text.append(segment.text.strip())
        
        result = TranscriptionResult(
            text=" ".join(full_text),
            language=detected_language,
            language_probability=info.language_probability,
            duration=round(info.duration, 3),
            segments=transcription_segments,
            all_words=all_words
        )
        
        print(f"Transcription complete. Total words: {len(all_words)}", file=sys.stderr)
        
        return result
    
    def detect_language(self, audio_path: str) -> Dict[str, float]:
        """Detect audio language"""
        segments, info = self.whisper_model.transcribe(
            audio_path,
            language=None,
            word_timestamps=False,
        )
        list(segments)  # Consume generator
        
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
    """CLI interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Forced Alignment Transcription Service")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--model", default="large-v2", help="Whisper model size")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--compute-type", default="int8", help="Compute type")
    parser.add_argument("--language", default=None, help="Language code (e.g., 'en', 'fr')")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--detect-language", action="store_true", help="Only detect language")
    
    args = parser.parse_args()
    
    try:
        service = ForcedAlignmentService(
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
            )
        
        result_dict = convert_to_json(result)
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, ensure_ascii=False, indent=2)
            print(f"Results saved to: {args.output}", file=sys.stderr)
        else:
            print(json.dumps(result_dict, ensure_ascii=False, indent=2))
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
