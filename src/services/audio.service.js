import { convertAudio, getAudioDuration, getAudioMetadata, validateAudioFile } from '../utils/audio.utils.js';
import { spawn } from 'child_process';
import path from 'path';
import fs from 'fs/promises';
import { v4 as uuidv4 } from 'uuid';
import config from '../config/index.js';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/**
 * Audio Processing Service
 * Handles audio conversion, validation, and analysis
 */
class AudioService {
  constructor() {
    this.pythonScript = path.join(__dirname, '../../python/audio_processor.py');
  }

  /**
   * Process uploaded audio file
   * @param {string} inputPath - Path to uploaded audio
   * @param {string} sermonId - Sermon ID
   * @param {object} options - Processing options
   * @param {boolean} options.skipAnalysis - Skip VAD analysis (saves time, WhisperX has its own VAD)
   * @returns {Promise<object>} Processing result
   */
  async processAudio(inputPath, sermonId, options = {}) {
    const { skipAnalysis = false } = options;
    console.log('Processing audio:', inputPath);

    // Validate audio
    const validation = await validateAudioFile(inputPath);
    if (!validation.valid) {
      throw new Error(validation.error);
    }

    // Get metadata
    const metadata = await getAudioMetadata(inputPath);
    console.log('Audio metadata:', metadata);

    // Convert to optimal format
    const outputFilename = `${sermonId}.${config.audio.format}`;
    const outputPath = path.join(config.paths.audio, outputFilename);

    console.log('Converting audio to optimal format...');
    await convertAudio(inputPath, outputPath);

    // Analyze audio (VAD, segments, etc.) - SKIP if using remote GPU (WhisperX has its own VAD)
    let analysis = null;
    if (!skipAnalysis) {
      console.log('Analyzing audio...');
      analysis = await this.analyzeAudio(outputPath);
    } else {
      console.log('Skipping audio analysis (WhisperX handles VAD internally)');
    }

    return {
      audioPath: outputPath,
      metadata,
      analysis,
    };
  }

  /**
   * Analyze audio using Python service
   * @param {string} audioPath - Path to audio file
   * @returns {Promise<object>} Analysis result
   */
  async analyzeAudio(audioPath) {
    const outputPath = path.join(
      config.paths.sync,
      `audio_analysis_${uuidv4()}.json`
    );

    const args = [
      this.pythonScript,
      audioPath,
      '--analyze',
      '--output', outputPath,
    ];

    try {
      await this._runPythonScript(args);

      const resultJson = await fs.readFile(outputPath, 'utf-8');
      const result = JSON.parse(resultJson);

      await fs.unlink(outputPath);

      return result;
    } catch (error) {
      console.error('Audio analysis error:', error.message);
      // Return minimal analysis if Python script fails
      return {
        duration: await getAudioDuration(audioPath),
        voice_segments: [],
        silence_segments: [],
      };
    }
  }

  /**
   * Detect voice activity
   * @param {string} audioPath - Path to audio file
   * @returns {Promise<Array>} Voice segments
   */
  async detectVoiceActivity(audioPath) {
    const outputPath = path.join(
      config.paths.sync,
      `vad_${uuidv4()}.json`
    );

    const args = [
      this.pythonScript,
      audioPath,
      '--vad',
      '--output', outputPath,
    ];

    try {
      await this._runPythonScript(args);

      const resultJson = await fs.readFile(outputPath, 'utf-8');
      const result = JSON.parse(resultJson);

      await fs.unlink(outputPath);

      return result.voice_segments || [];
    } catch (error) {
      console.error('VAD error:', error.message);
      return [];
    }
  }

  /**
   * Detect potential voice-over segments
   * Uses pauses to identify where language switches might occur
   * @param {object} analysis - Audio analysis result
   * @param {number} pauseThreshold - Minimum pause to indicate voice-over
   * @returns {Array} Segments with voice-over indicators
   */
  detectVoiceOverSegments(analysis, pauseThreshold = 1.5) {
    if (!analysis.voice_segments || analysis.voice_segments.length === 0) {
      return [];
    }

    const segments = [];

    for (let i = 0; i < analysis.voice_segments.length; i++) {
      const segment = analysis.voice_segments[i];
      const pauseBefore = i > 0
        ? segment.start - analysis.voice_segments[i - 1].end
        : 0;

      segments.push({
        index: i,
        start: segment.start,
        end: segment.end,
        duration: segment.duration,
        pauseBefore,
        likelyVoiceOver: pauseBefore > pauseThreshold,
        type: pauseBefore > pauseThreshold ? 'after_pause' : 'continuous',
      });
    }

    return segments;
  }

  /**
   * Correlate transcription segments with audio analysis
   * @param {Array} transcriptionSegments - Segments from Whisper
   * @param {Array} voiceSegments - Segments from VAD
   * @returns {Array} Correlated segments
   */
  correlateSegments(transcriptionSegments, voiceSegments) {
    const correlated = [];

    for (const transSegment of transcriptionSegments) {
      // Find overlapping voice segments
      const overlapping = voiceSegments.filter(vs =>
        vs.start < transSegment.end && vs.end > transSegment.start
      );

      correlated.push({
        ...transSegment,
        voiceSegments: overlapping,
        hasVoiceOverPattern: this._detectVoiceOverPattern(transSegment, overlapping),
      });
    }

    return correlated;
  }

  /**
   * Detect voice-over pattern in segment
   * @private
   */
  _detectVoiceOverPattern(transcriptionSegment, voiceSegments) {
    if (voiceSegments.length === 0) return false;

    // Calculate speech density
    const totalVoiceDuration = voiceSegments.reduce((sum, vs) => sum + vs.duration, 0);
    const segmentDuration = transcriptionSegment.end - transcriptionSegment.start;
    const speechDensity = totalVoiceDuration / segmentDuration;

    // Low speech density might indicate voice-over (pauses between languages)
    return speechDensity < 0.7;
  }

  /**
   * Run Python script
   * @private
   */
  _runPythonScript(args) {
    return new Promise((resolve, reject) => {
      const python = spawn('python', args);

      let stderr = '';

      python.stdout.on('data', (data) => {
        process.stdout.write(data);
      });

      python.stderr.on('data', (data) => {
        stderr += data.toString();
        process.stderr.write(data);
      });

      python.on('close', (code) => {
        if (code !== 0) {
          reject(new Error(`Python script exited with code ${code}\n${stderr}`));
        } else {
          resolve();
        }
      });

      python.on('error', (error) => {
        reject(new Error(`Failed to start Python script: ${error.message}`));
      });
    });
  }

  /**
   * Clean up temporary audio files
   * @param {Array<string>} filePaths - Paths to delete
   * @returns {Promise<void>}
   */
  async cleanup(filePaths) {
    for (const filePath of filePaths) {
      try {
        await fs.unlink(filePath);
        console.log('Deleted:', filePath);
      } catch (error) {
        console.warn(`Failed to delete ${filePath}:`, error.message);
      }
    }
  }
}

export default new AudioService();
