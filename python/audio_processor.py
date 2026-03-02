"""
Audio Processing Service
Handles Voice Activity Detection, language separation, and audio analysis
"""

import os
import sys
import json
import numpy as np
import librosa
import soundfile as sf
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, asdict

try:
    import webrtcvad
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False
    print("Warning: webrtcvad not available. VAD functionality limited.", file=sys.stderr)

@dataclass
class VoiceSegment:
    """Represents a voice activity segment"""
    start: float
    end: float
    duration: float
    confidence: float = 1.0

@dataclass
class AudioAnalysis:
    """Audio analysis results"""
    duration: float
    sample_rate: int
    channels: int
    voice_segments: List[VoiceSegment]
    silence_segments: List[VoiceSegment]
    total_speech_time: float
    total_silence_time: float
    speech_ratio: float

class AudioProcessor:
    """Audio processing and analysis"""
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize audio processor
        
        Args:
            sample_rate: Target sample rate for processing
        """
        self.sample_rate = sample_rate
        
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Load and resample to target sample rate
        audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        
        return audio, sr
    
    def detect_voice_activity(
        self,
        audio_path: str,
        aggressiveness: int = 3,
        frame_duration_ms: int = 30,
        min_speech_duration: float = 0.25,
        min_silence_duration: float = 0.5
    ) -> List[VoiceSegment]:
        """
        Detect voice activity in audio using WebRTC VAD
        
        Args:
            audio_path: Path to audio file
            aggressiveness: VAD aggressiveness (0-3, 3 is most aggressive)
            frame_duration_ms: Frame duration in milliseconds (10, 20, or 30)
            min_speech_duration: Minimum speech segment duration in seconds
            min_silence_duration: Minimum silence duration to split segments
            
        Returns:
            List of VoiceSegment objects
        """
        if not WEBRTC_AVAILABLE:
            # Fallback to energy-based VAD
            return self._energy_based_vad(audio_path)
        
        # Load audio
        audio, sr = self.load_audio(audio_path)
        
        # Convert to 16-bit PCM
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # Initialize VAD
        vad = webrtcvad.Vad(aggressiveness)
        
        # Calculate frame size
        frame_size = int(sr * frame_duration_ms / 1000)
        
        # Process frames
        segments = []
        is_speech = False
        speech_start = 0.0
        silence_duration = 0.0
        
        for i in range(0, len(audio_int16), frame_size):
            frame = audio_int16[i:i + frame_size]
            
            # Pad if necessary
            if len(frame) < frame_size:
                frame = np.pad(frame, (0, frame_size - len(frame)))
            
            timestamp = i / sr
            
            try:
                is_voice = vad.is_speech(frame.tobytes(), sr)
            except:
                # If VAD fails, assume not speech
                is_voice = False
            
            if is_voice:
                if not is_speech:
                    # Start of speech
                    speech_start = timestamp
                    is_speech = True
                silence_duration = 0.0
            else:
                if is_speech:
                    silence_duration += frame_duration_ms / 1000.0
                    
                    # Check if silence is long enough to end segment
                    if silence_duration >= min_silence_duration:
                        speech_end = timestamp - silence_duration
                        duration = speech_end - speech_start
                        
                        # Only add if segment is long enough
                        if duration >= min_speech_duration:
                            segments.append(VoiceSegment(
                                start=speech_start,
                                end=speech_end,
                                duration=duration
                            ))
                        
                        is_speech = False
                        silence_duration = 0.0
        
        # Add final segment if still in speech
        if is_speech:
            speech_end = len(audio_int16) / sr
            duration = speech_end - speech_start
            if duration >= min_speech_duration:
                segments.append(VoiceSegment(
                    start=speech_start,
                    end=speech_end,
                    duration=duration
                ))
        
        return segments
    
    def _energy_based_vad(
        self,
        audio_path: str,
        frame_length: int = 2048,
        hop_length: int = 512,
        top_db: int = 30
    ) -> List[VoiceSegment]:
        """
        Fallback energy-based voice activity detection
        
        Args:
            audio_path: Path to audio file
            frame_length: Frame length for analysis
            hop_length: Hop length between frames
            top_db: Threshold below reference to consider silence
            
        Returns:
            List of VoiceSegment objects
        """
        audio, sr = self.load_audio(audio_path)
        
        # Split into non-silent intervals
        intervals = librosa.effects.split(
            audio,
            top_db=top_db,
            frame_length=frame_length,
            hop_length=hop_length
        )
        
        segments = []
        for start_frame, end_frame in intervals:
            start_time = start_frame / sr
            end_time = end_frame / sr
            duration = end_time - start_time
            
            segments.append(VoiceSegment(
                start=start_time,
                end=end_time,
                duration=duration,
                confidence=0.8  # Lower confidence for energy-based
            ))
        
        return segments
    
    def analyze_audio(self, audio_path: str) -> AudioAnalysis:
        """
        Comprehensive audio analysis
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            AudioAnalysis object
        """
        # Load audio
        audio, sr = self.load_audio(audio_path)
        duration = len(audio) / sr
        
        # Detect voice activity
        voice_segments = self.detect_voice_activity(audio_path)
        
        # Calculate silence segments
        silence_segments = []
        if voice_segments:
            # Silence before first voice
            if voice_segments[0].start > 0.1:
                silence_segments.append(VoiceSegment(
                    start=0,
                    end=voice_segments[0].start,
                    duration=voice_segments[0].start
                ))
            
            # Silences between voice segments
            for i in range(len(voice_segments) - 1):
                silence_start = voice_segments[i].end
                silence_end = voice_segments[i + 1].start
                silence_duration = silence_end - silence_start
                
                if silence_duration > 0.1:
                    silence_segments.append(VoiceSegment(
                        start=silence_start,
                        end=silence_end,
                        duration=silence_duration
                    ))
            
            # Silence after last voice
            if voice_segments[-1].end < duration - 0.1:
                silence_segments.append(VoiceSegment(
                    start=voice_segments[-1].end,
                    end=duration,
                    duration=duration - voice_segments[-1].end
                ))
        
        # Calculate statistics
        total_speech_time = sum(seg.duration for seg in voice_segments)
        total_silence_time = sum(seg.duration for seg in silence_segments)
        speech_ratio = total_speech_time / duration if duration > 0 else 0
        
        return AudioAnalysis(
            duration=duration,
            sample_rate=sr,
            channels=1,
            voice_segments=voice_segments,
            silence_segments=silence_segments,
            total_speech_time=total_speech_time,
            total_silence_time=total_silence_time,
            speech_ratio=speech_ratio
        )
    
    def extract_segment(
        self,
        audio_path: str,
        start: float,
        end: float,
        output_path: Optional[str] = None
    ) -> str:
        """
        Extract audio segment
        
        Args:
            audio_path: Input audio file
            start: Start time in seconds
            end: End time in seconds
            output_path: Output file path (optional)
            
        Returns:
            Path to extracted segment
        """
        audio, sr = self.load_audio(audio_path)
        
        # Calculate sample indices
        start_sample = int(start * sr)
        end_sample = int(end * sr)
        
        # Extract segment
        segment = audio[start_sample:end_sample]
        
        # Generate output path if not provided
        if output_path is None:
            base = os.path.splitext(audio_path)[0]
            output_path = f"{base}_segment_{start:.2f}_{end:.2f}.wav"
        
        # Save segment
        sf.write(output_path, segment, sr)
        
        return output_path
    
    def detect_language_segments(
        self,
        audio_path: str,
        voice_segments: List[VoiceSegment],
        min_segment_duration: float = 2.0
    ) -> List[Dict]:
        """
        Detect potential language switching points based on pauses
        
        Args:
            audio_path: Path to audio file
            voice_segments: List of detected voice segments
            min_segment_duration: Minimum segment duration for language detection
            
        Returns:
            List of segment dictionaries with metadata
        """
        segments = []
        
        for i, seg in enumerate(voice_segments):
            # Check if there's a significant pause before this segment
            pause_before = 0.0
            if i > 0:
                pause_before = seg.start - voice_segments[i - 1].end
            
            # Classify segment
            segment_type = "continuous"
            if pause_before > 1.5:  # Significant pause suggests language switch
                segment_type = "after_pause"
            
            segments.append({
                "index": i,
                "start": seg.start,
                "end": seg.end,
                "duration": seg.duration,
                "pause_before": pause_before,
                "type": segment_type,
                "likely_language_switch": pause_before > 1.5
            })
        
        return segments

def convert_to_json(obj):
    """Convert dataclass to JSON-serializable dict"""
    if hasattr(obj, '__dict__'):
        return asdict(obj)
    return obj

def main():
    """CLI interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Audio Processing Service")
    parser.add_argument("audio_path", help="Path to audio file")
    parser.add_argument("--analyze", action="store_true", help="Analyze audio")
    parser.add_argument("--vad", action="store_true", help="Detect voice activity")
    parser.add_argument("--output", help="Output JSON file")
    
    args = parser.parse_args()
    
    try:
        processor = AudioProcessor()
        
        if args.analyze:
            result = processor.analyze_audio(args.audio_path)
        elif args.vad:
            segments = processor.detect_voice_activity(args.audio_path)
            result = {"voice_segments": segments}
        else:
            result = processor.analyze_audio(args.audio_path)
        
        # Convert to dict
        result_dict = convert_to_json(result)
        
        # Output
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result_dict, f, indent=2)
            print(f"Results saved to: {args.output}", file=sys.stderr)
        else:
            print(json.dumps(result_dict, indent=2))
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
