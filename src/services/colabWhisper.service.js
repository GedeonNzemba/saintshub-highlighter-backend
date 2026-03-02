/**
 * Colab WhisperX Service
 * 
 * Sends audio files to Google Colab/RunPod for transcription using large-v3 model
 * on GPU (16GB+ VRAM) instead of local GPU.
 * 
 * Usage:
 * 1. Deploy whisperx_api_server.py to RunPod or run in Google Colab
 * 2. Set COLAB_WHISPER_URL in your .env to the ngrok/public URL
 * 3. Optional: Set DIRECT_URL_MODE=true to use /transcribe-from-url endpoint
 * 
 * Endpoints:
 * - /transcribe         - Upload audio file (default)
 * - /transcribe-from-url - Send URL for direct download on GPU server (20% faster)
 */

import fs from 'fs';
import path from 'path';
import FormData from 'form-data';
import fetch from 'node-fetch';

class ColabWhisperService {
  constructor(colabUrl) {
    this.colabUrl = colabUrl?.replace(/\/$/, ''); // Remove trailing slash
    this.isAvailable = false;
    this.supportsUrlMode = false; // Whether /transcribe-from-url is available
    this.lastHealthCheck = null;
  }

  /**
   * Check if Colab service is available
   */
  async checkHealth() {
    if (!this.colabUrl) {
      return { available: false, reason: 'COLAB_WHISPER_URL not configured' };
    }

    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 10000);
      
      const response = await fetch(`${this.colabUrl}/health`, {
        method: 'GET',
        signal: controller.signal,
        headers: {
          'ngrok-skip-browser-warning': 'true'
        }
      });
      
      clearTimeout(timeout);

      if (response.ok) {
        const data = await response.json();
        this.isAvailable = true;
        
        // Check if /transcribe-from-url endpoint is available
        this.supportsUrlMode = data.endpoints?.includes('/transcribe-from-url') || false;
        
        this.lastHealthCheck = {
          timestamp: new Date().toISOString(),
          supportsUrlMode: this.supportsUrlMode,
          ...data
        };
        return { available: true, supportsUrlMode: this.supportsUrlMode, ...data };
      } else {
        this.isAvailable = false;
        return { available: false, reason: `HTTP ${response.status}` };
      }
    } catch (error) {
      this.isAvailable = false;
      return { 
        available: false, 
        reason: error.message,
        hint: 'Make sure Colab/RunPod server is running and URL is correct'
      };
    }
  }

  /**
   * Transcribe audio from URL - downloads directly on GPU server (FASTER)
   * Uses async job polling to avoid ngrok SSL timeout
   * 
   * @param {string} audioUrl - URL to audio file (e.g., R2 public URL)
   * @param {object} options - Options { language, onProgress }
   * @returns {Promise<object>} - Transcription result
   */
  async transcribeFromUrl(audioUrl, options = {}) {
    const { language = null, onProgress = null } = options;

    if (!this.colabUrl) {
      throw new Error('COLAB_WHISPER_URL not configured. Set it in .env file.');
    }

    const fileName = decodeURIComponent(audioUrl.split('/').pop());
    console.log(`[ColabWhisper] URL Mode: ${fileName}`);
    console.log(`[ColabWhisper] GPU server will download directly from: ${audioUrl}`);
    
    if (onProgress) {
      onProgress({
        stage: 'uploading',
        progress: 5,
        message: `GPU server downloading ${fileName}...`,
        details: { mode: 'url', url: audioUrl }
      });
    }

    try {
      // Start async job
      console.log(`[ColabWhisper] Starting async job at ${this.colabUrl}/transcribe-from-url`);
      
      const startResponse = await fetch(`${this.colabUrl}/transcribe-from-url`, {
        method: 'POST',
        headers: { 
          'Content-Type': 'application/json',
          'ngrok-skip-browser-warning': 'true'
        },
        body: JSON.stringify({
          audio_url: audioUrl,
          language: language
        }),
      });

      if (!startResponse.ok) {
        const errorText = await startResponse.text();
        throw new Error(`Failed to start job: ${startResponse.status} - ${errorText}`);
      }

      const startData = await startResponse.json();
      
      // Check if server returned result directly (old sync mode)
      if (startData.all_words || startData.segments) {
        console.log(`[ColabWhisper] ✅ Complete! ${startData.all_words?.length || 0} words transcribed`);
        if (onProgress) {
          onProgress({
            stage: 'complete',
            progress: 100,
            message: `Complete! ${startData.all_words?.length || 0} words transcribed`,
            details: { words: startData.all_words?.length || 0 }
          });
        }
        return startData;
      }
      
      // Async mode - poll for completion
      const jobId = startData.job_id;
      if (!jobId) {
        throw new Error('Server did not return job_id');
      }
      
      console.log(`[ColabWhisper] Job started: ${jobId}`);
      
      if (onProgress) {
        onProgress({
          stage: 'transcribing',
          progress: 20,
          message: 'Processing on GPU (large-v3 model)...',
          details: { model: 'large-v3', device: 'cuda', mode: 'url', jobId }
        });
      }

      // Poll for completion
      const pollInterval = 5000; // 5 seconds
      const maxWait = 60 * 60 * 1000; // 1 hour max
      const startTime = Date.now();
      
      while (Date.now() - startTime < maxWait) {
        await new Promise(resolve => setTimeout(resolve, pollInterval));
        
        try {
          const statusResponse = await fetch(`${this.colabUrl}/job/${jobId}`, {
            method: 'GET',
            headers: { 'ngrok-skip-browser-warning': 'true' }
          });
          
          if (!statusResponse.ok) {
            console.log(`[ColabWhisper] Poll failed (HTTP ${statusResponse.status}), retrying...`);
            continue;
          }
          
          const status = await statusResponse.json();
          const elapsed = Math.round((Date.now() - startTime) / 1000);
          
          if (status.status === 'complete') {
            const result = status.result;
            console.log(`[ColabWhisper] ✅ Complete! ${result.all_words?.length || 0} words in ${elapsed}s`);
            
            if (onProgress) {
              onProgress({
                stage: 'complete',
                progress: 100,
                message: `Complete! ${result.all_words?.length || 0} words transcribed`,
                details: {
                  words: result.all_words?.length || 0,
                  segments: result.segments?.length || 0,
                  duration: result.duration,
                  downloadTime: result.download_time
                }
              });
            }
            
            return result;
          } else if (status.status === 'failed') {
            throw new Error(`Transcription failed: ${status.error || 'Unknown error'}`);
          } else {
            // Still processing
            const progress = status.status === 'aligning' ? 80 : 40;
            console.log(`[ColabWhisper] Status: ${status.status} (${elapsed}s elapsed)`);
            
            if (onProgress) {
              onProgress({
                stage: 'transcribing',
                progress: progress,
                message: `${status.status}... (${elapsed}s)`,
                details: { status: status.status, elapsed }
              });
            }
          }
        } catch (pollError) {
          // Network error during poll - retry
          console.log(`[ColabWhisper] Poll error: ${pollError.message}, retrying...`);
        }
      }
      
      throw new Error(`Job timed out after ${maxWait / 1000}s`);

    } catch (error) {
      if (error.code === 'ECONNREFUSED' || error.code === 'ENOTFOUND') {
        throw new Error(
          'Cannot connect to Colab/RunPod. Make sure:\n' +
          '1. Server is running\n' +
          '2. URL is correct in .env\n' +
          '3. Session hasn\'t timed out'
        );
      }
      throw error;
    }
  }

  /**
   * Transcribe audio file using Colab GPU
   * 
   * @param {string} audioPath - Path to audio file
   * @param {object} options - Options { language, onProgress }
   * @returns {Promise<object>} - Transcription result
   */
  async transcribe(audioPath, options = {}) {
    const { language = null, onProgress = null } = options;

    if (!this.colabUrl) {
      throw new Error('COLAB_WHISPER_URL not configured. Set it in .env file.');
    }

    // Check if file exists
    if (!fs.existsSync(audioPath)) {
      throw new Error(`Audio file not found: ${audioPath}`);
    }

    // Get file info
    const stats = fs.statSync(audioPath);
    const fileSizeMB = stats.size / (1024 * 1024);
    const fileName = path.basename(audioPath);

    console.log(`[ColabWhisper] Uploading ${fileName} (${fileSizeMB.toFixed(1)} MB) to Colab...`);
    
    if (onProgress) {
      onProgress({
        stage: 'uploading',
        progress: 5,
        message: `Uploading ${fileName} to Colab GPU...`,
        details: { fileSizeMB: fileSizeMB.toFixed(1) }
      });
    }

    // Create form data with audio file
    const formData = new FormData();
    formData.append('audio', fs.createReadStream(audioPath), {
      filename: fileName,
      contentType: 'audio/wav'
    });
    
    if (language) {
      formData.append('language', language);
    }

    try {
      if (onProgress) {
        onProgress({
          stage: 'transcribing',
          progress: 20,
          message: 'Processing on GPU (large-v3 model)...',
          details: { model: 'large-v3', device: 'cuda' }
        });
      }

      // Send to Colab using node-fetch with FormData
      console.log(`[ColabWhisper] Sending to ${this.colabUrl}/transcribe`);
      
      const response = await fetch(`${this.colabUrl}/transcribe`, {
        method: 'POST',
        body: formData,
        headers: {
          ...formData.getHeaders(),
          'ngrok-skip-browser-warning': 'true'
        },
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Colab API error: ${response.status} - ${errorText}`);
      }

      const result = await response.json();

      if (result.error) {
        throw new Error(`Colab transcription error: ${result.error}`);
      }

      console.log(`[ColabWhisper] ✅ Complete! ${result.all_words?.length || 0} words transcribed`);

      if (onProgress) {
        onProgress({
          stage: 'complete',
          progress: 100,
          message: `Complete! ${result.all_words?.length || 0} words transcribed`,
          details: {
            words: result.all_words?.length || 0,
            segments: result.segments?.length || 0,
            duration: result.duration
          }
        });
      }

      return result;

    } catch (error) {
      // Enhance error messages
      if (error.code === 'ECONNREFUSED' || error.code === 'ENOTFOUND') {
        throw new Error(
          'Cannot connect to Colab. Make sure:\n' +
          '1. Colab notebook is running\n' +
          '2. ngrok URL is correct in .env\n' +
          '3. Colab session hasn\'t timed out'
        );
      }
      
      if (error.type === 'request-timeout' || error.name === 'AbortError') {
        throw new Error(
          'Colab request timed out. The audio file may be too large.\n' +
          'Try splitting into smaller chunks or check Colab for errors.'
        );
      }

      throw error;
    }
  }
}

// Singleton instance
let colabService = null;

/**
 * Get or create Colab service instance
 */
export function getColabWhisperService() {
  if (!colabService) {
    const colabUrl = process.env.COLAB_WHISPER_URL;
    colabService = new ColabWhisperService(colabUrl);
  }
  return colabService;
}

/**
 * Check if Colab mode is enabled and available
 */
export async function isColabAvailable() {
  const service = getColabWhisperService();
  const health = await service.checkHealth();
  return health.available;
}

export default ColabWhisperService;
