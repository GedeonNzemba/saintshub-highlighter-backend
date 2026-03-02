import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

dotenv.config();

const config = {
  // Server
  port: parseInt(process.env.PORT || '3000', 10),
  nodeEnv: process.env.NODE_ENV || 'development',
  
  // Python Service
  pythonServiceUrl: process.env.PYTHON_SERVICE_URL || 'http://localhost:5000',
  
  // File Paths
  paths: {
    root: path.resolve(__dirname, '../..'),
    upload: path.resolve(__dirname, '../../data/uploads'),
    audio: path.resolve(__dirname, '../../data/audio'),
    text: path.resolve(__dirname, '../../data/text'),
    sync: path.resolve(__dirname, '../../data/syncs'),
  },
  
  // Whisper Configuration - Using WhisperX with GPU acceleration
  // CHUNKED PROCESSING: handles any audio length (1-5+ hours)
  // GPU MEMORY PROTECTION: limits memory to 85% to prevent system freeze
  whisper: {
    model: process.env.WHISPER_MODEL || 'large-v3',  // Best quality model
    device: process.env.WHISPER_DEVICE || 'cuda',    // Use GPU (RTX 3050)
    computeType: process.env.WHISPER_COMPUTE_TYPE || 'float16',  // Fastest on GPU
    batchSize: parseInt(process.env.WHISPER_BATCH_SIZE || '8', 10),  // Reduced for 4GB VRAM
    chunkDuration: parseInt(process.env.WHISPER_CHUNK_DURATION || '600', 10),  // 10 minutes
    timeout: parseInt(process.env.WHISPER_TIMEOUT || '7200000', 10), // 2 hours for very long audio
  },
  
  // Alignment Configuration
  alignment: {
    minConfidence: parseFloat(process.env.MIN_CONFIDENCE || '0.45'),
    maxWordGap: parseFloat(process.env.MAX_WORD_GAP || '3.0'),
  },
  
  // Audio Processing
  audio: {
    sampleRate: parseInt(process.env.SAMPLE_RATE || '16000', 10),
    format: process.env.AUDIO_FORMAT || 'wav',
  },
  
  // Limits
  limits: {
    maxFileSize: parseInt(process.env.MAX_FILE_SIZE || '500000000', 10), // 500MB
    maxAudioDuration: parseInt(process.env.MAX_AUDIO_DURATION || '18000', 10), // 5 hours
  },
};

export default config;
