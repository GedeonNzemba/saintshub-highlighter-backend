import ffmpeg from 'fluent-ffmpeg';
import path from 'path';
import fs from 'fs/promises';
import { v4 as uuidv4 } from 'uuid';
import config from '../config/index.js';

/**
 * Convert audio to optimal format for processing
 * @param {string} inputPath - Input audio file path
 * @param {string} outputPath - Output audio file path (optional)
 * @returns {Promise<string>} Path to converted audio
 */
export async function convertAudio(inputPath, outputPath = null) {
  if (!outputPath) {
    const outputDir = config.paths.audio;
    const filename = `${uuidv4()}.${config.audio.format}`;
    outputPath = path.join(outputDir, filename);
  }
  
  return new Promise((resolve, reject) => {
    ffmpeg(inputPath)
      .toFormat(config.audio.format)
      .audioChannels(1) // Mono
      .audioFrequency(config.audio.sampleRate)
      .on('end', () => resolve(outputPath))
      .on('error', (err) => reject(err))
      .save(outputPath);
  });
}

/**
 * Get audio duration in seconds
 * @param {string} filePath - Audio file path
 * @returns {Promise<number>} Duration in seconds
 */
export async function getAudioDuration(filePath) {
  return new Promise((resolve, reject) => {
    ffmpeg.ffprobe(filePath, (err, metadata) => {
      if (err) {
        reject(err);
      } else {
        resolve(metadata.format.duration);
      }
    });
  });
}

/**
 * Get audio metadata
 * @param {string} filePath - Audio file path
 * @returns {Promise<object>} Audio metadata
 */
export async function getAudioMetadata(filePath) {
  return new Promise((resolve, reject) => {
    ffmpeg.ffprobe(filePath, (err, metadata) => {
      if (err) {
        reject(err);
      } else {
        resolve({
          duration: metadata.format.duration,
          bitRate: metadata.format.bit_rate,
          format: metadata.format.format_name,
          codec: metadata.streams[0]?.codec_name,
          sampleRate: metadata.streams[0]?.sample_rate,
          channels: metadata.streams[0]?.channels,
        });
      }
    });
  });
}

/**
 * Extract audio segment
 * @param {string} inputPath - Input audio file
 * @param {number} startTime - Start time in seconds
 * @param {number} duration - Duration in seconds
 * @param {string} outputPath - Output file path (optional)
 * @returns {Promise<string>} Path to extracted segment
 */
export async function extractSegment(inputPath, startTime, duration, outputPath = null) {
  if (!outputPath) {
    const outputDir = config.paths.audio;
    const filename = `segment_${uuidv4()}.${config.audio.format}`;
    outputPath = path.join(outputDir, filename);
  }
  
  return new Promise((resolve, reject) => {
    ffmpeg(inputPath)
      .setStartTime(startTime)
      .setDuration(duration)
      .toFormat(config.audio.format)
      .audioChannels(1)
      .audioFrequency(config.audio.sampleRate)
      .on('end', () => resolve(outputPath))
      .on('error', (err) => reject(err))
      .save(outputPath);
  });
}

/**
 * Validate audio file
 * @param {string} filePath - Audio file path
 * @returns {Promise<{valid: boolean, error?: string}>}
 */
export async function validateAudioFile(filePath) {
  try {
    const metadata = await getAudioMetadata(filePath);
    
    if (metadata.duration > config.limits.maxAudioDuration) {
      return {
        valid: false,
        error: `Audio duration (${metadata.duration}s) exceeds maximum allowed (${config.limits.maxAudioDuration}s)`,
      };
    }
    
    if (!metadata.codec) {
      return {
        valid: false,
        error: 'Invalid audio codec',
      };
    }
    
    return { valid: true };
  } catch (error) {
    return {
      valid: false,
      error: `Failed to validate audio: ${error.message}`,
    };
  }
}

/**
 * Calculate audio file checksum
 * @param {string} filePath - Audio file path
 * @returns {Promise<string>} MD5 checksum
 */
export async function calculateChecksum(filePath) {
  const crypto = await import('crypto');
  const data = await fs.readFile(filePath);
  return crypto.createHash('md5').update(data).digest('hex');
}

/**
 * Normalize audio volume
 * @param {string} inputPath - Input audio file
 * @param {string} outputPath - Output file path (optional)
 * @returns {Promise<string>} Path to normalized audio
 */
export async function normalizeVolume(inputPath, outputPath = null) {
  if (!outputPath) {
    const outputDir = config.paths.audio;
    const filename = `normalized_${uuidv4()}.${config.audio.format}`;
    outputPath = path.join(outputDir, filename);
  }
  
  return new Promise((resolve, reject) => {
    ffmpeg(inputPath)
      .audioFilters('loudnorm')
      .toFormat(config.audio.format)
      .on('end', () => resolve(outputPath))
      .on('error', (err) => reject(err))
      .save(outputPath);
  });
}

/**
 * Split audio by silence (useful for voice-over detection)
 * @param {string} inputPath - Input audio file
 * @param {number} silenceThreshold - Silence threshold in dB (e.g., -30)
 * @param {number} minSilenceDuration - Minimum silence duration in seconds
 * @returns {Promise<Array<{start: number, end: number}>>} Array of segments
 */
export async function detectSilenceSegments(inputPath, silenceThreshold = -30, minSilenceDuration = 0.5) {
  return new Promise((resolve, reject) => {
    const segments = [];
    let currentSegment = { start: 0 };
    
    ffmpeg(inputPath)
      .audioFilters(`silencedetect=n=${silenceThreshold}dB:d=${minSilenceDuration}`)
      .on('stderr', (stderrLine) => {
        // Parse silence detection output
        const silenceStartMatch = stderrLine.match(/silence_start: ([\d.]+)/);
        const silenceEndMatch = stderrLine.match(/silence_end: ([\d.]+)/);
        
        if (silenceStartMatch) {
          currentSegment.end = parseFloat(silenceStartMatch[1]);
          if (currentSegment.end - currentSegment.start > 0.1) {
            segments.push({ ...currentSegment });
          }
        }
        
        if (silenceEndMatch) {
          currentSegment = { start: parseFloat(silenceEndMatch[1]) };
        }
      })
      .on('end', () => {
        // Add final segment
        getAudioDuration(inputPath).then(duration => {
          if (duration - currentSegment.start > 0.1) {
            segments.push({ start: currentSegment.start, end: duration });
          }
          resolve(segments);
        });
      })
      .on('error', reject)
      .format('null')
      .pipe();
  });
}
