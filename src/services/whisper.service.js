import { spawn } from 'child_process';
import path from 'path';
import fs from 'fs/promises';
import { v4 as uuidv4 } from 'uuid';
import config from '../config/index.js';
import { fileURLToPath } from 'url';
import { getColabWhisperService, isColabAvailable } from './colabWhisper.service.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/**
 * Whisper Service - Interface to Python WhisperX implementation
 * Uses wav2vec2-based forced alignment for accurate word-level timestamps
 * INDUSTRY STANDARD SOLUTION
 * 
 * SUPPORTS TWO MODES:
 * 1. LOCAL MODE: Uses local GPU/CPU (set COLAB_WHISPER_URL= or unset)
 * 2. COLAB MODE: Uses Google Colab GPU (set COLAB_WHISPER_URL=https://xxx.ngrok.io)
 * 
 * Colab mode is recommended for GPUs with less than 8GB VRAM (e.g., RTX 3050)
 * as large-v2 model requires ~10GB VRAM.
 */
class WhisperService {
  constructor() {
    // Use WhisperX for industry-standard forced alignment with wav2vec2
    this.pythonScript = path.join(__dirname, '../../python/whisperx_service.py');
    this.colabService = null;
    this.useColab = false;
  }

  /**
   * Initialize and check if Colab mode should be used
   */
  async _initColabMode() {
    if (this.colabService === null) {
      this.colabService = getColabWhisperService();
      
      // Check if Colab is configured and available
      if (process.env.COLAB_WHISPER_URL) {
        console.log('Checking Colab GPU availability...');
        const health = await this.colabService.checkHealth();
        
        if (health.available) {
          this.useColab = true;
          console.log('✅ Colab GPU mode ENABLED');
          console.log(`   Model: ${health.model}`);
          console.log(`   GPU Memory: ${health.gpu_memory_used_gb}GB used`);
        } else {
          this.useColab = false;
          console.log('⚠️ Colab configured but not available:', health.reason);
          console.log('   Falling back to local processing');
          if (health.hint) console.log(`   Hint: ${health.hint}`);
        }
      } else {
        this.useColab = false;
        console.log('Local GPU/CPU mode (set COLAB_WHISPER_URL to use Colab GPU)');
      }
    }
    return this.useColab;
  }

  /**
   * Transcribe audio file with word-level timestamps using WhisperX forced alignment
   * Uses chunked processing for unlimited audio length (1-5+ hours)
   * 
   * Automatically uses Colab GPU if COLAB_WHISPER_URL is set and available,
   * otherwise falls back to local processing.
   * 
   * @param {string} audioPath - Path to audio file
   * @param {string} language - Language code (optional, auto-detect if null)
   * @param {object} options - Additional options (audioUrl for URL mode)
   * @returns {Promise<object>} Transcription result with accurate word timestamps
   */
  async transcribe(audioPath, language = null, options = {}) {
    // Check if we should use Colab
    await this._initColabMode();
    
    if (this.useColab) {
      return this._transcribeWithColab(audioPath, language, options);
    } else {
      return this._transcribeLocal(audioPath, language, options);
    }
  }

  /**
   * Transcribe audio directly from URL (GPU server downloads directly)
   * Much faster than uploading large files through ngrok
   * 
   * @param {string} audioUrl - Public URL to audio file (e.g., R2 URL)
   * @param {string} language - Language code
   * @param {object} options - Additional options
   * @returns {Promise<object>} Transcription result
   */
  async transcribeFromUrl(audioUrl, language = null, options = {}) {
    await this._initColabMode();
    
    if (!this.useColab) {
      throw new Error('URL mode requires Colab/RunPod GPU server');
    }
    
    if (!this.colabService.supportsUrlMode) {
      throw new Error('GPU server does not support URL mode. Update server.');
    }
    
    const { onProgress = null } = options;
    
    console.log('='.repeat(60));
    console.log('🌐 Using URL MODE for transcription (large-v3)');
    console.log('='.repeat(60));
    console.log('Audio URL:', audioUrl);
    console.log('Language:', language || 'auto-detect');
    console.log('='.repeat(60));
    
    try {
      const result = await this.colabService.transcribeFromUrl(audioUrl, {
        language,
        onProgress
      });
      
      console.log('='.repeat(60));
      console.log(`✅ URL mode transcription complete!`);
      console.log(`Words: ${result.all_words?.length || 0}`);
      console.log(`Segments: ${result.segments?.length || 0}`);
      console.log('='.repeat(60));
      
      return result;
    } catch (error) {
      console.error('❌ URL mode transcription failed:', error.message);
      throw new Error(`URL mode transcription failed: ${error.message}`);
    }
  }

  /**
   * Check if URL mode is supported
   */
  async supportsUrlMode() {
    await this._initColabMode();
    return this.useColab && this.colabService?.supportsUrlMode;
  }

  /**
   * Transcribe using Google Colab GPU
   * @private
   */
  async _transcribeWithColab(audioPath, language, options) {
    const { onProgress = null } = options;
    
    console.log('='.repeat(60));
    console.log('🌐 Using COLAB GPU for transcription (large-v3)');
    console.log('='.repeat(60));
    console.log('Audio:', audioPath);
    console.log('Language:', language || 'auto-detect');
    console.log('='.repeat(60));
    
    try {
      const result = await this.colabService.transcribe(audioPath, {
        language,
        onProgress
      });
      
      console.log('='.repeat(60));
      console.log(`✅ Colab transcription complete!`);
      console.log(`Words: ${result.all_words?.length || 0}`);
      console.log(`Segments: ${result.segments?.length || 0}`);
      console.log('='.repeat(60));
      
      return result;
    } catch (error) {
      console.error('❌ Colab transcription failed:', error.message);
      
      // DO NOT fall back to local GPU - it will freeze the laptop!
      // The user's RTX 3050 (4GB) cannot handle large-v2 model (needs 10GB)
      throw new Error(
        `Colab transcription failed: ${error.message}\n\n` +
        'Please check:\n' +
        '1. Is your Colab notebook still running?\n' +
        '2. Re-run all cells in Colab if session expired\n' +
        '3. Update COLAB_WHISPER_URL in .env if ngrok URL changed\n\n' +
        'Local GPU fallback is DISABLED to prevent system freeze.'
      );
    }
  }

  /**
   * Transcribe using local GPU/CPU
   * @private
   */
  async _transcribeLocal(audioPath, language, options) {
    const {
      model = config.whisper.model,
      device = config.whisper.device,
      computeType = config.whisper.computeType,
      batchSize = config.whisper.batchSize,
      chunkDuration = config.whisper.chunkDuration,
      onProgress = null,  // Callback for progress updates
    } = options;

    // Generate output path and progress file
    const outputPath = path.join(
      config.paths.sync,
      `transcription_${uuidv4()}.json`
    );
    const progressPath = path.join(
      config.paths.sync,
      `progress_${uuidv4()}.json`
    );

    // Build command for WhisperX with chunked processing
    const args = [
      this.pythonScript,
      audioPath,
      '--model', model,
      '--device', device,
      '--compute-type', computeType,
      '--batch-size', batchSize.toString(),
      '--chunk-duration', chunkDuration.toString(),
      '--output', outputPath,
      '--progress-file', progressPath,
    ];

    if (language) {
      args.push('--language', language);
    }

    try {
      console.log('='.repeat(60));
      console.log('Starting WhisperX transcription with chunked processing');
      console.log('='.repeat(60));
      console.log('Audio:', audioPath);
      console.log('Language:', language || 'auto-detect');
      console.log('Device:', device);
      console.log('Compute type:', computeType);
      console.log('Batch size:', batchSize);
      console.log('Chunk duration:', chunkDuration, 'seconds');
      console.log('='.repeat(60));

      await this._runPythonScriptWithProgress(args, progressPath, onProgress);

      // Read result
      const resultJson = await fs.readFile(outputPath, 'utf-8');
      const result = JSON.parse(resultJson);

      // Clean up temporary files
      await fs.unlink(outputPath).catch(() => {});
      await fs.unlink(progressPath).catch(() => {});

      console.log('='.repeat(60));
      console.log(`WhisperX transcription complete!`);
      console.log(`Words: ${result.all_words?.length || 0}`);
      console.log(`Segments: ${result.segments?.length || 0}`);
      console.log('='.repeat(60));

      return result;
    } catch (error) {
      // Clean up on error
      await fs.unlink(outputPath).catch(() => {});
      await fs.unlink(progressPath).catch(() => {});
      
      console.error('Transcription error:', error.message);
      throw new Error(`Transcription failed: ${error.message}`);
    }
  }

  /**
   * Run Python script with progress tracking
   * @private
   */
  _runPythonScriptWithProgress(args, progressPath, onProgress) {
    return new Promise((resolve, reject) => {
      const python = spawn('python', args);

      let stderr = '';
      let timeout;
      let progressInterval;

      // Set timeout
      timeout = setTimeout(() => {
        clearInterval(progressInterval);
        python.kill('SIGTERM');
        reject(new Error(`Python script timed out after ${config.whisper.timeout}ms`));
      }, config.whisper.timeout);

      // Poll progress file for updates
      if (onProgress) {
        progressInterval = setInterval(async () => {
          try {
            const progressJson = await fs.readFile(progressPath, 'utf-8');
            const progress = JSON.parse(progressJson);
            onProgress(progress);
          } catch {
            // Progress file may not exist yet or be partially written
          }
        }, 500);  // Poll every 500ms
      }

      python.stdout.on('data', (data) => {
        process.stdout.write(data);
      });

      python.stderr.on('data', (data) => {
        const text = data.toString();
        stderr += text;
        // Print progress lines more nicely
        if (text.includes('[') && text.includes('%]')) {
          process.stdout.write(text);
        } else {
          process.stderr.write(data);
        }
      });

      python.on('close', (code) => {
        clearTimeout(timeout);
        if (progressInterval) clearInterval(progressInterval);
        
        if (code !== 0 && code !== null) {
          reject(new Error(`Python script exited with code ${code}`));
        } else {
          resolve();
        }
      });

      python.on('error', (error) => {
        clearTimeout(timeout);
        if (progressInterval) clearInterval(progressInterval);
        reject(new Error(`Failed to start Python script: ${error.message}`));
      });
    });
  }

  /**
   * Detect language of audio
   * @param {string} audioPath - Path to audio file
   * @returns {Promise<{language: string, probability: number}>}
   */
  async detectLanguage(audioPath) {
    const outputPath = path.join(
      config.paths.sync,
      `language_${uuidv4()}.json`
    );

    const args = [
      this.pythonScript,
      audioPath,
      '--detect-language',
      '--output', outputPath,
    ];

    try {
      await this._runPythonScript(args);

      const resultJson = await fs.readFile(outputPath, 'utf-8');
      const result = JSON.parse(resultJson);

      await fs.unlink(outputPath);

      return result;
    } catch (error) {
      throw new Error(`Language detection failed: ${error.message}`);
    }
  }

  /**
   * Run Python script and handle output
   * @private
   * @param {Array<string>} args - Command arguments
   * @returns {Promise<void>}
   */
  _runPythonScript(args) {
    return new Promise((resolve, reject) => {
      const python = spawn('python', args);

      let stderr = '';
      let timeout;

      // Set timeout
      timeout = setTimeout(() => {
        python.kill('SIGTERM');
        reject(new Error(`Python script timed out after ${config.whisper.timeout}ms`));
      }, config.whisper.timeout);

      python.stdout.on('data', (data) => {
        // Python script outputs to stderr for logging
        process.stdout.write(data);
      });

      python.stderr.on('data', (data) => {
        stderr += data.toString();
        process.stderr.write(data);
      });

      python.on('close', (code) => {
        clearTimeout(timeout);
        if (code !== 0 && code !== null) {
          reject(new Error(`Python script exited with code ${code}\n${stderr}`));
        } else {
          resolve();
        }
      });

      python.on('error', (error) => {
        clearTimeout(timeout);
        reject(new Error(`Failed to start Python script: ${error.message}`));
      });
    });
  }

  /**
   * Extract word timestamps from transcription result
   * @param {object} transcriptionResult - Result from transcribe()
   * @returns {Array<{word: string, start: number, end: number, probability: number}>}
   */
  extractWordTimestamps(transcriptionResult) {
    if (!transcriptionResult.all_words) {
      return [];
    }

    return transcriptionResult.all_words.map(w => ({
      word: w.word,
      start: w.start,
      end: w.end,
      probability: w.probability || 1.0,
    }));
  }

  /**
   * Group words by time gaps (useful for voice-over detection)
   * @param {Array} words - Array of word timestamps
   * @param {number} maxGap - Maximum gap in seconds to consider same group
   * @returns {Array<Array>}
   */
  groupWordsByGaps(words, maxGap = 1.5) {
    if (words.length === 0) return [];

    const groups = [];
    let currentGroup = [words[0]];

    for (let i = 1; i < words.length; i++) {
      const gap = words[i].start - words[i - 1].end;

      if (gap > maxGap) {
        groups.push(currentGroup);
        currentGroup = [words[i]];
      } else {
        currentGroup.push(words[i]);
      }
    }

    groups.push(currentGroup);

    return groups;
  }

  /**
   * Detect potential language switches based on pauses
   * @param {Array} words - Array of word timestamps
   * @param {number} pauseThreshold - Pause duration to indicate language switch
   * @returns {Array<{start: number, end: number, words: Array}>}
   */
  detectLanguageSegments(words, pauseThreshold = 2.0) {
    const groups = this.groupWordsByGaps(words, pauseThreshold);

    return groups.map((wordGroup, index) => ({
      index,
      start: wordGroup[0].start,
      end: wordGroup[wordGroup.length - 1].end,
      wordCount: wordGroup.length,
      words: wordGroup,
      pauseBefore: index > 0 ? wordGroup[0].start - groups[index - 1][groups[index - 1].length - 1].end : 0,
    }));
  }
}

export default new WhisperService();
