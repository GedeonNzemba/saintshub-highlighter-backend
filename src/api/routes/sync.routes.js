import express from 'express';
import { upload, handleUploadError } from '../middleware/upload.js';
import { asyncHandler } from '../middleware/error.js';
import whisperService from '../../services/whisper.service.js';
import audioService from '../../services/audio.service.js';
import alignmentService from '../../services/alignment.service.js';
import storageService from '../../services/storage.service.js';
import webvttService from '../../services/webvtt.service.js';
import r2Service from '../../services/r2.service.js';
import { parseSermonData, matchSegmentsToSpans, generateSermonSync } from '../../utils/sermon.utils.js';
import fs from 'fs/promises';

const router = express.Router();

// =============================================================================
// PREFETCH UTILITIES - Download next sermon while processing current one
// =============================================================================

// Cache for prefetched audio files: Map<audioUrl, { path: string, promise: Promise }>
const prefetchCache = new Map();

/**
 * Prefetch audio file from URL (download in background)
 * @param {string} audioUrl - URL to download from
 * @param {string} sermonId - Sermon ID for filename
 * @returns {Promise<string>} - Path to downloaded file
 */
async function prefetchAudioFile(audioUrl, sermonId) {
  // Check if already prefetching
  if (prefetchCache.has(audioUrl)) {
    console.log(`[PREFETCH] Already cached/downloading: ${audioUrl}`);
    return prefetchCache.get(audioUrl).promise;
  }

  const path = await import('path');
  const https = await import('https');
  const http = await import('http');
  const { createWriteStream } = await import('fs');

  const urlParts = new URL(audioUrl);
  const originalFilename = decodeURIComponent(urlParts.pathname.split('/').pop());
  const ext = path.default.extname(originalFilename) || '.m4a';
  const localAudioPath = path.default.join(process.cwd(), 'data', 'uploads', `prefetch_${sermonId}${ext}`);

  // Ensure directory exists
  await fs.mkdir(path.default.dirname(localAudioPath), { recursive: true });

  const downloadPromise = new Promise((resolve, reject) => {
    const protocol = audioUrl.startsWith('https') ? https.default : http.default;
    const file = createWriteStream(localAudioPath);

    console.log(`[PREFETCH] Starting download: ${originalFilename}`);

    protocol.get(audioUrl, (response) => {
      if (response.statusCode === 301 || response.statusCode === 302) {
        protocol.get(response.headers.location, (redirectResponse) => {
          if (redirectResponse.statusCode !== 200) {
            reject(new Error(`Failed to prefetch audio: HTTP ${redirectResponse.statusCode}`));
            return;
          }
          redirectResponse.pipe(file);
          file.on('finish', () => {
            file.close();
            console.log(`[PREFETCH] Complete: ${originalFilename}`);
            resolve(localAudioPath);
          });
        }).on('error', reject);
      } else if (response.statusCode !== 200) {
        reject(new Error(`Failed to prefetch audio: HTTP ${response.statusCode}`));
      } else {
        response.pipe(file);
        file.on('finish', () => {
          file.close();
          console.log(`[PREFETCH] Complete: ${originalFilename}`);
          resolve(localAudioPath);
        });
      }
    }).on('error', reject);
  });

  // Store in cache
  prefetchCache.set(audioUrl, { path: localAudioPath, promise: downloadPromise });

  return downloadPromise;
}

/**
 * Get prefetched file path if available, or download now
 * @param {string} audioUrl - URL to download from
 * @param {string} sermonId - Sermon ID for filename
 * @returns {Promise<string>} - Path to downloaded file
 */
async function getPrefetchedOrDownload(audioUrl, sermonId) {
  const cached = prefetchCache.get(audioUrl);
  
  if (cached) {
    try {
      const path = await cached.promise;
      // Check file exists
      await fs.access(path);
      console.log(`[PREFETCH] Using prefetched file: ${path}`);
      prefetchCache.delete(audioUrl); // Clear from cache
      return path;
    } catch (error) {
      console.log(`[PREFETCH] Cached file not ready, downloading...`);
      prefetchCache.delete(audioUrl);
    }
  }

  // Download directly if not prefetched
  return prefetchAudioFile(audioUrl, sermonId);
}

/**
 * POST /api/sync/upload
 * Upload audio and text files
 */
router.post(
  '/upload',
  upload.fields([
    { name: 'audio', maxCount: 1 },
    { name: 'text', maxCount: 1 },
  ]),
  handleUploadError,
  asyncHandler(async (req, res) => {
    const { title, language } = req.body;
    const audioFile = req.files?.audio?.[0];
    const textFile = req.files?.text?.[0];

    if (!audioFile || !textFile) {
      return res.status(400).json({
        success: false,
        error: 'Both audio and text files are required',
      });
    }

    if (!title) {
      return res.status(400).json({
        success: false,
        error: 'Title is required',
      });
    }

    // Create sermon entry
    const sermonId = await storageService.createSermon({
      title,
      language: language || null,
    });

    res.json({
      success: true,
      sermonId,
      files: {
        audio: audioFile.originalname,
        text: textFile.originalname,
      },
      message: 'Files uploaded successfully. Use /process endpoint to start processing.',
    });

    // Store file paths temporarily
    req.app.locals.uploads = req.app.locals.uploads || {};
    req.app.locals.uploads[sermonId] = {
      audioPath: audioFile.path,
      textPath: textFile.path,
    };
  })
);

/**
 * POST /api/sync/process/:sermonId
 * Process sermon to generate sync data
 */
router.post(
  '/process/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    const { language } = req.body;

    // Get uploaded files
    const uploads = req.app.locals.uploads?.[sermonId];
    if (!uploads) {
      return res.status(404).json({
        success: false,
        error: 'Sermon not found or files not uploaded',
      });
    }

    // Create processing job
    const jobId = await storageService.createJob(sermonId, 'sync_generation');

    res.json({
      success: true,
      jobId,
      message: 'Processing started. Use /status endpoint to check progress.',
    });

    // Process asynchronously
    processSermon(sermonId, jobId, uploads, language).catch(error => {
      console.error('Processing error:', error);
      storageService.updateJob(jobId, {
        status: 'failed',
        error: error.message,
      });
    });
  })
);

/**
 * GET /api/sync/status/:jobId
 * Get processing job status
 */
router.get(
  '/status/:jobId',
  asyncHandler(async (req, res) => {
    const { jobId } = req.params;
    const job = await storageService.getJob(jobId);

    if (!job) {
      return res.status(404).json({
        success: false,
        error: 'Job not found',
      });
    }

    res.json({
      success: true,
      job: {
        id: job.id,
        sermonId: job.sermon_id,
        type: job.type,
        status: job.status,
        progress: job.progress,
        result: job.result,
        error: job.error,
        createdAt: job.created_at,
        completedAt: job.completed_at,
      },
    });
  })
);

/**
 * GET /api/sync/sermon/:language/:dateCode
 * Get sermon from R2 by language folder and date code
 * This is the primary endpoint for fetching sermons from R2
 */
router.get(
  '/sermon/:language/:dateCode',
  asyncHandler(async (req, res) => {
    const { language, dateCode } = req.params;
    
    // Build R2 key - handle both with and without .json extension
    const r2Key = dateCode.endsWith('.json') 
      ? `${language}/${dateCode}` 
      : `${language}/${dateCode}.json`;
    
    console.log(`Fetching sermon from R2: ${r2Key}`);
    
    try {
      const syncData = await r2Service.downloadSermonSync(r2Key);
      
      if (!syncData) {
        return res.status(404).json({
          success: false,
          error: 'Sermon not found in R2',
        });
      }
      
      res.json({
        success: true,
        sermon: {
          id: r2Key,
          title: syncData.title || syncData.sermonData?.Result?.Title,
          language: syncData.language || language,
          duration: syncData.duration,
          status: 'completed',
          dateCode: syncData.dateCode || dateCode.replace('.json', ''),
        },
        syncData,
        source: 'r2',
      });
    } catch (error) {
      console.error('Failed to load from R2:', error);
      return res.status(500).json({
        success: false,
        error: 'Failed to load sermon from R2: ' + error.message,
      });
    }
  })
);

/**
 * GET /api/sync/sermon/:sermonId
 * Get sermon and sync data (legacy endpoint for local storage / UUID-based IDs)
 * For R2 sermons, use /sermon/:language/:dateCode instead
 */
router.get(
  '/sermon/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    
    // Check if this matches dateCode pattern (for backwards compatibility)
    const isDateCode = /^\d{2}-\d{4}[A-Z]{0,2}$/i.test(sermonId) || /^[A-Z]{2,3}\d{2}-\d{4}[A-Z]{0,2}$/i.test(sermonId);
    
    if (isDateCode) {
      // Try to find in R2 - need language from query param
      const { language } = req.query;
      if (language) {
        try {
          const r2Key = `${language}/${sermonId}.json`;
          const syncData = await r2Service.downloadSermonSync(r2Key);
          
          if (syncData) {
            return res.json({
              success: true,
              sermon: {
                id: r2Key,
                title: syncData.title || syncData.sermonData?.Result?.Title,
                language: syncData.language,
                duration: syncData.duration,
                status: 'completed',
                dateCode: syncData.dateCode,
              },
              syncData,
              source: 'r2',
            });
          }
        } catch (error) {
          console.warn('R2 lookup failed:', error.message);
        }
      }
    }
    
    // Fallback to local storage for legacy UUIDs
    const sermon = await storageService.getSermon(sermonId);

    if (!sermon) {
      return res.status(404).json({
        success: false,
        error: 'Sermon not found',
      });
    }

    // Load text if available
    let text = null;
    if (sermon.text_path) {
      try {
        text = await storageService.loadTextFile(sermon.text_path);
      } catch (error) {
        console.warn('Failed to load text:', error);
      }
    }

    // Load sync data if available
    let syncData = null;
    if (sermon.sync_path) {
      try {
        syncData = await storageService.loadSyncData(sermonId);
      } catch (error) {
        console.warn('Failed to load sync data:', error);
      }
    }

    res.json({
      success: true,
      sermon: {
        id: sermon.id,
        title: sermon.title,
        language: sermon.language,
        duration: sermon.duration,
        status: sermon.status,
        createdAt: sermon.created_at,
        updatedAt: sermon.updated_at,
      },
      text,
      syncData,
      source: 'local',
    });
  })
);

/**
 * GET /api/sync/sermons
 * Get sermons from R2 with pagination support
 * Titles are fetched from R2 object metadata (no file downloads needed)
 * Supports query params: ?language=French&limit=50&offset=0
 */
router.get(
  '/sermons',
  asyncHandler(async (req, res) => {
    const { language, limit = 50, offset = 0 } = req.query;
    
    const options = {
      limit: parseInt(limit, 10),
      offset: parseInt(offset, 10),
    };
    
    // Fetch from R2 with pagination
    const result = await r2Service.listSermons(language || null, options);
    
    // Transform to expected format
    const sermons = result.sermons.map(s => ({
      id: s.key,
      title: s.title || s.dateCode,
      language: s.language,
      dateCode: s.dateCode,
      status: 'completed',
      lastModified: s.lastModified,
      publicUrl: s.publicUrl,
      source: 'r2',
    }));

    res.json({
      success: true,
      sermons,
      pagination: {
        total: result.total,
        limit: result.limit,
        offset: result.offset,
        hasMore: result.hasMore,
        currentPage: Math.floor(result.offset / result.limit) + 1,
        totalPages: Math.ceil(result.total / result.limit),
      },
      source: 'r2',
    });
  })
);

/**
 * DELETE /api/sync/sermon/:language/:dateCode
 * Delete sermon from R2 by language and dateCode
 */
router.delete(
  '/sermon/:language/:dateCode',
  asyncHandler(async (req, res) => {
    const { language, dateCode } = req.params;
    const r2Key = dateCode.endsWith('.json') 
      ? `${language}/${dateCode}` 
      : `${language}/${dateCode}.json`;
    
    const success = await r2Service.deleteSermon(r2Key);

    res.json({
      success,
      message: success ? 'Sermon deleted from R2' : 'Failed to delete sermon',
    });
  })
);

/**
 * DELETE /api/sync/sermon/:sermonId
 * Delete sermon (legacy local storage)
 */
router.delete(
  '/sermon/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    await storageService.deleteSermon(sermonId);

    res.json({
      success: true,
      message: 'Sermon deleted successfully',
    });
  })
);

/**
 * GET /api/sync/sermon/:sermonId/vtt
 * Get WebVTT file for sermon
 */
router.get(
  '/sermon/:sermonId/vtt',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    
    const syncData = await storageService.loadSyncData(sermonId);
    
    if (!syncData || !syncData.webvtt) {
      return res.status(404).json({
        success: false,
        error: 'WebVTT not found for this sermon',
      });
    }
    
    res.setHeader('Content-Type', 'text/vtt');
    res.setHeader('Content-Disposition', `inline; filename="${sermonId}.vtt"`);
    res.send(syncData.webvtt);
  })
);

/**
 * POST /api/sync/reprocess/:sermonId
 * Reprocess an existing sermon to regenerate sync data
 */
router.post(
  '/reprocess/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    const sermon = await storageService.getSermon(sermonId);

    if (!sermon) {
      return res.status(404).json({
        success: false,
        error: 'Sermon not found',
      });
    }

    if (!sermon.audio_path || !sermon.text_path) {
      return res.status(400).json({
        success: false,
        error: 'Sermon missing audio or text files',
      });
    }

    // Create processing job
    const jobId = await storageService.createJob(sermonId, 'sync_regeneration');

    res.json({
      success: true,
      jobId,
      message: 'Reprocessing started. Use /status endpoint to check progress.',
    });

    // Reprocess asynchronously
    reprocessSermon(sermonId, jobId, sermon).catch(error => {
      console.error('Reprocessing error:', error);
      storageService.updateJob(jobId, {
        status: 'failed',
        error: error.message,
      });
    });
  })
);

/**
 * Process sermon (internal function)
 */
async function processSermon(sermonId, jobId, uploads, language) {
  try {
    // Update job status
    await storageService.updateJob(jobId, { status: 'processing', progress: 10 });

    // Step 1: Process audio
    console.log('Step 1: Processing audio...');
    const audioResult = await audioService.processAudio(uploads.audioPath, sermonId);
    await storageService.updateJob(jobId, { progress: 25 });

    // Step 2: Read text
    console.log('Step 2: Reading text...');
    const textContent = await fs.readFile(uploads.textPath, 'utf-8');
    const textPath = await storageService.saveTextFile(sermonId, textContent);
    await storageService.updateJob(jobId, { progress: 30 });

    // Step 3: Transcribe audio (chunked processing)
    console.log('Step 3: Transcribing audio (chunked processing)...');
    const transcription = await whisperService.transcribe(
      audioResult.audioPath,
      language,
      {
        onProgress: async (progress) => {
          // Map transcription progress (10-95%) to job progress (30-60%)
          const transcriptionProgress = progress.progress || 0;
          const jobProgress = 30 + Math.round((transcriptionProgress / 100) * 30);
          
          console.log(`[PROGRESS] ${progress.stage}: ${progress.message || ''} (${transcriptionProgress}%)`);
          
          await storageService.updateJob(jobId, { progress: Math.min(60, jobProgress) });
        }
      }
    );
    await storageService.updateJob(jobId, { progress: 60 });

    // Step 4: Align text
    console.log('Step 4: Aligning text with audio...');
    const alignment = await alignmentService.alignText(
      textContent,
      transcription.all_words
    );
    await storageService.updateJob(jobId, { progress: 85 });

    // Step 5: Generate sync data with ORIGINAL TEXT (not transcribed)
    console.log('Step 5: Generating sync data with ORIGINAL TEXT...');
    
    // Generate segments from aligned paragraphs - uses ORIGINAL TEXT
    const segments = alignment.paragraphs
      .filter(p => p.startTime !== null && p.endTime !== null)
      .map((p, idx) => ({
        id: idx,
        text: p.text,  // ORIGINAL TEXT from user's file
        start: p.startTime,
        end: p.endTime,
        synced: true,
      }));
    
    // Generate WebVTT content (industry standard)
    const webvttContent = webvttService.generateWebVTTFromAlignment(alignment.paragraphs);
    
    const syncData = {
      sermonId,
      language: transcription.language,
      duration: audioResult.metadata.duration,
      // Segments use ORIGINAL TEXT with timestamps
      segments,
      // WebVTT format for industry standard compatibility
      webvtt: webvttContent,
      stats: alignment.stats,
      createdAt: new Date().toISOString(),
    };

    // Save sync data
    const syncPath = await storageService.saveSyncData(sermonId, syncData);

    // Update sermon
    await storageService.updateSermon(sermonId, {
      audioPath: audioResult.audioPath,
      textPath,
      syncPath,
      duration: audioResult.metadata.duration,
      language: transcription.language,
      status: 'completed',
    });

    // Update job
    await storageService.updateJob(jobId, {
      status: 'completed',
      progress: 100,
      result: {
        sermonId,
        paragraphCount: syncData.paragraphs.length,
        duration: syncData.duration,
        alignmentStats: alignment.stats,
      },
    });

    // Cleanup temporary files
    await audioService.cleanup([uploads.audioPath]);

    console.log('Processing complete:', sermonId);
  } catch (error) {
    console.error('Processing failed:', error);
    await storageService.updateJob(jobId, {
      status: 'failed',
      error: error.message,
    });
    throw error;
  }
}

/**
 * Reprocess existing sermon (internal function)
 */
async function reprocessSermon(sermonId, jobId, sermon) {
  try {
    // Update job status
    await storageService.updateJob(jobId, { status: 'processing', progress: 10 });

    // Step 1: Read existing text (for reference/future use)
    console.log('Step 1: Reading text...');
    const textContent = await storageService.loadTextFile(sermon.text_path);
    await storageService.updateJob(jobId, { progress: 20 });

    // Step 2: Transcribe audio with WhisperX (chunked processing)
    console.log('Step 2: Transcribing audio with WhisperX (chunked processing)...');
    const transcription = await whisperService.transcribe(
      sermon.audio_path,
      sermon.language,
      {
        onProgress: async (progress) => {
          // Map transcription progress (10-95%) to job progress (20-70%)
          const transcriptionProgress = progress.progress || 0;
          const jobProgress = 20 + Math.round((transcriptionProgress / 100) * 50);
          
          console.log(`[PROGRESS] ${progress.stage}: ${progress.message || ''} (${transcriptionProgress}%)`);
          
          await storageService.updateJob(jobId, { progress: Math.min(70, jobProgress) });
        }
      }
    );
    await storageService.updateJob(jobId, { progress: 70 });

    // Step 3: Use WhisperX segments directly (phrase-level highlighting)
    console.log('Step 3: Generating sync data from WhisperX segments...');
    console.log(`WhisperX produced ${transcription.segments?.length || 0} phrase segments`);
    
    // Use WhisperX segments directly - these are phrase-level, not full paragraphs
    // WhisperX segments have accurate timestamps from forced alignment
    const segments = (transcription.segments || []).map((seg, idx) => ({
      id: idx,
      text: seg.text.trim(),  // WhisperX segment text (phrase)
      start: seg.start,
      end: seg.end,
      synced: true,
      wordCount: seg.words?.length || 0,
    }));

    await storageService.updateJob(jobId, { progress: 85 });

    // Generate WebVTT from WhisperX segments
    const webvttLines = ['WEBVTT', ''];
    segments.forEach((seg, idx) => {
      const startTime = formatVTTTime(seg.start);
      const endTime = formatVTTTime(seg.end);
      webvttLines.push(`${idx + 1}`);
      webvttLines.push(`${startTime} --> ${endTime}`);
      webvttLines.push(seg.text);
      webvttLines.push('');
    });
    const webvttContent = webvttLines.join('\n');
    
    const syncData = {
      sermonId,
      language: transcription.language,
      duration: sermon.duration || transcription.duration,
      // WhisperX phrase-level segments with accurate timestamps
      segments,
      // Original text preserved for reference
      originalText: textContent,
      // WebVTT format for industry standard compatibility
      webvtt: webvttContent,
      stats: {
        totalSegments: segments.length,
        alignedSegments: segments.length,
        successRate: 1.0,
        avgConfidence: 0.85,
        totalWords: transcription.all_words?.length || 0,
      },
      createdAt: new Date().toISOString(),
    };

    // Save sync data
    const syncPath = await storageService.saveSyncData(sermonId, syncData);

    // Update sermon
    await storageService.updateSermon(sermonId, {
      syncPath,
      status: 'completed',
    });

    // Update job
    await storageService.updateJob(jobId, {
      status: 'completed',
      progress: 100,
      result: {
        sermonId,
        segmentCount: syncData.segments.length,
        duration: syncData.duration,
        stats: syncData.stats,
      },
    });

    console.log('Reprocessing complete:', sermonId);
    console.log(`Generated ${segments.length} phrase-level segments for highlighting`);
  } catch (error) {
    console.error('Reprocessing failed:', error);
    await storageService.updateJob(jobId, {
      status: 'failed',
      error: error.message,
    });
    throw error;
  }
}

/**
 * Format time for WebVTT (HH:MM:SS.mmm)
 */
function formatVTTTime(seconds) {
  const hrs = Math.floor(seconds / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  const secs = Math.floor(seconds % 60);
  const ms = Math.round((seconds % 1) * 1000);
  return `${hrs.toString().padStart(2, '0')}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}.${ms.toString().padStart(3, '0')}`;
}

/**
 * POST /api/sync/sermon-sync
 * Process audio with sermon JSON data for styled HTML highlighting
 * Uses the original sermon format with st spans
 */
router.post(
  '/sermon-sync',
  upload.fields([{ name: 'audio', maxCount: 1 }]),
  handleUploadError,
  asyncHandler(async (req, res) => {
    // Debug logging FIRST
    console.log('=== SERMON-SYNC REQUEST ===');
    console.log('req.body:', req.body);
    console.log('req.files:', req.files);
    
    const { sermonData, language } = req.body;
    const audioFile = req.files?.audio?.[0];

    console.log('sermonData type:', typeof sermonData);
    console.log('sermonData length:', sermonData ? String(sermonData).length : 0);
    console.log('audioFile:', audioFile ? audioFile.originalname : 'MISSING');

    if (!audioFile) {
      console.log('ERROR: Audio file is required');
      return res.status(400).json({
        success: false,
        error: 'Audio file is required',
      });
    }

    if (!sermonData) {
      console.log('ERROR: Sermon data is required');
      return res.status(400).json({
        success: false,
        error: 'Sermon data is required',
      });
    }

    // Parse sermon data
    let parsedSermonData;
    try {
      parsedSermonData = typeof sermonData === 'string' 
        ? JSON.parse(sermonData) 
        : sermonData;
    } catch (e) {
      return res.status(400).json({
        success: false,
        error: 'Invalid sermon data JSON',
      });
    }

    // Create sermon entry
    const sermonId = await storageService.createSermon({
      title: parsedSermonData.Result?.Title || 'Untitled Sermon',
      language: language || 'fr',
    });

    // Store file path temporarily
    req.app.locals.uploads = req.app.locals.uploads || {};
    req.app.locals.uploads[sermonId] = {
      audioPath: audioFile.path,
      sermonData: parsedSermonData,
    };

    // Create processing job
    const jobId = await storageService.createJob(sermonId, 'sermon_sync');

    res.json({
      success: true,
      sermonId,
      jobId,
      message: 'Sermon sync processing started. Use /status endpoint to check progress.',
    });

    // Process asynchronously
    processSermonSync(sermonId, jobId, audioFile.path, parsedSermonData, language).catch(error => {
      console.error('Sermon sync error:', error);
      storageService.updateJob(jobId, {
        status: 'failed',
        error: error.message,
      });
    });
  })
);

/**
 * GET /api/sync/sermon-sync/:sermonId
 * Get sermon sync data with styled HTML sections
 */
router.get(
  '/sermon-sync/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    
    const syncData = await storageService.loadSyncData(sermonId);
    
    if (!syncData) {
      return res.status(404).json({
        success: false,
        error: 'Sync data not found',
      });
    }

    res.json({
      success: true,
      syncData,
    });
  })
);

/**
 * POST /api/sync/test-sermon-sync
 * Test endpoint: Process sermon sync with local test data
 */
router.post(
  '/test-sermon-sync',
  asyncHandler(async (req, res) => {
    const { audioPath } = req.body;
    
    // Load test sermon data
    const sermonDataPath = 'c:/Users/nzemb/Documents/gedeon/saintshub-project/servers/highlighter/test/sermonRequest.json';
    const sermonDataRaw = await fs.readFile(sermonDataPath, 'utf-8');
    const sermonData = JSON.parse(sermonDataRaw);

    // Create sermon entry
    const sermonId = await storageService.createSermon({
      title: sermonData.Result?.Title || 'Test Sermon',
      language: 'fr',
    });

    // Create processing job
    const jobId = await storageService.createJob(sermonId, 'sermon_sync');

    res.json({
      success: true,
      sermonId,
      jobId,
      message: 'Test sermon sync started.',
    });

    // Process asynchronously
    const testAudioPath = audioPath || 'c:/Users/nzemb/Documents/gedeon/saintshub-project/servers/highlighter/backend/data/audio/f049eb38-01e7-457a-bc71-a9ebc2c15701.wav';
    processSermonSync(sermonId, jobId, testAudioPath, sermonData, 'fr').catch(error => {
      console.error('Test sermon sync error:', error);
      storageService.updateJob(jobId, {
        status: 'failed',
        error: error.message,
      });
    });
  })
);

/**
 * POST /api/sync/sermon-sync-url
 * Process sermon sync from audio URL (no file upload needed)
 * Used when selecting audio from R2 bucket
 */
router.post(
  '/sermon-sync-url',
  asyncHandler(async (req, res) => {
    const { audioUrl, sermonData, language } = req.body;

    if (!audioUrl) {
      return res.status(400).json({
        success: false,
        error: 'Audio URL is required',
      });
    }

    if (!sermonData) {
      return res.status(400).json({
        success: false,
        error: 'Sermon data is required',
      });
    }

    // Parse sermon data if string
    let parsedSermonData;
    try {
      parsedSermonData = typeof sermonData === 'string' 
        ? JSON.parse(sermonData) 
        : sermonData;
    } catch (e) {
      return res.status(400).json({
        success: false,
        error: 'Invalid sermon data JSON',
      });
    }

    // Create sermon entry
    const sermonId = await storageService.createSermon({
      title: parsedSermonData.Result?.Title || 'Untitled Sermon',
      language: language || 'en',
    });

    // Create processing job
    const jobId = await storageService.createJob(sermonId, 'sermon_sync_url');

    res.json({
      success: true,
      sermonId,
      jobId,
      message: 'Sermon sync processing started. Use /status endpoint to check progress.',
    });

    // Process asynchronously - download audio then process
    processSermonSyncFromUrl(sermonId, jobId, audioUrl, parsedSermonData, language).catch(error => {
      console.error('Sermon sync from URL error:', error);
      storageService.updateJob(jobId, {
        status: 'failed',
        error: error.message,
      });
    });
  })
);

// ==========================================
// BULK PROCESSING
// ==========================================

// Store for bulk processing queues
const bulkProcessingQueues = new Map();

/**
 * POST /api/sync/bulk-process
 * Queue multiple sermons for processing
 */
router.post(
  '/bulk-process',
  asyncHandler(async (req, res) => {
    const { sermons, language } = req.body;

    if (!sermons || !Array.isArray(sermons) || sermons.length === 0) {
      return res.status(400).json({
        success: false,
        error: 'Sermons array is required',
      });
    }

    // Create a bulk job ID
    const bulkJobId = `bulk_${Date.now()}_${Math.random().toString(36).substring(7)}`;
    
    // Initialize bulk queue
    const bulkQueue = {
      id: bulkJobId,
      language,
      totalSermons: sermons.length,
      processedCount: 0,
      successCount: 0,
      failedCount: 0,
      status: 'processing',
      currentSermon: null,
      sermons: sermons.map((sermon, index) => ({
        index,
        audioUrl: sermon.audioUrl,
        audioFilename: sermon.audioFilename,
        sermonData: sermon.sermonData,
        title: sermon.sermonData?.Result?.Title || `Sermon ${index + 1}`,
        status: 'pending',
        sermonId: null,
        jobId: null,
        error: null,
        progress: 0,
      })),
      createdAt: new Date().toISOString(),
    };

    bulkProcessingQueues.set(bulkJobId, bulkQueue);

    res.json({
      success: true,
      bulkJobId,
      totalSermons: sermons.length,
      message: `Bulk processing started for ${sermons.length} sermons`,
    });

    // Start processing asynchronously
    processBulkQueue(bulkJobId).catch(error => {
      console.error('Bulk processing error:', error);
      const queue = bulkProcessingQueues.get(bulkJobId);
      if (queue) {
        queue.status = 'failed';
        queue.error = error.message;
      }
    });
  })
);

/**
 * GET /api/sync/bulk-status/:bulkJobId
 * Get status of bulk processing job
 */
router.get(
  '/bulk-status/:bulkJobId',
  asyncHandler(async (req, res) => {
    const { bulkJobId } = req.params;
    const queue = bulkProcessingQueues.get(bulkJobId);

    if (!queue) {
      return res.status(404).json({
        success: false,
        error: 'Bulk job not found',
      });
    }

    res.json({
      success: true,
      bulkJob: {
        id: queue.id,
        status: queue.status,
        totalSermons: queue.totalSermons,
        processedCount: queue.processedCount,
        successCount: queue.successCount,
        failedCount: queue.failedCount,
        currentSermon: queue.currentSermon,
        overallProgress: Math.round((queue.processedCount / queue.totalSermons) * 100),
        sermons: queue.sermons.map(s => ({
          index: s.index,
          title: s.title,
          audioFilename: s.audioFilename,
          status: s.status,
          sermonId: s.sermonId,
          progress: s.progress,
          error: s.error,
        })),
      },
    });
  })
);

/**
 * POST /api/sync/bulk-cancel/:bulkJobId
 * Cancel a bulk processing job
 */
router.post(
  '/bulk-cancel/:bulkJobId',
  asyncHandler(async (req, res) => {
    const { bulkJobId } = req.params;
    const queue = bulkProcessingQueues.get(bulkJobId);

    if (!queue) {
      return res.status(404).json({
        success: false,
        error: 'Bulk job not found',
      });
    }

    queue.status = 'cancelled';
    
    // Mark pending sermons as cancelled
    queue.sermons.forEach(sermon => {
      if (sermon.status === 'pending') {
        sermon.status = 'cancelled';
      }
    });

    res.json({
      success: true,
      message: 'Bulk processing cancelled',
      processedCount: queue.processedCount,
      successCount: queue.successCount,
    });
  })
);

/**
 * Process bulk queue - processes sermons one by one with prefetch optimization
 */
async function processBulkQueue(bulkJobId) {
  const queue = bulkProcessingQueues.get(bulkJobId);
  if (!queue) return;

  console.log(`\n=== STARTING BULK PROCESSING: ${bulkJobId} ===`);
  console.log(`Total sermons: ${queue.totalSermons}`);
  console.log(`[PREFETCH] Enabled - will download next sermon while processing current`);

  for (let i = 0; i < queue.sermons.length; i++) {
    const sermon = queue.sermons[i];
    const nextSermon = queue.sermons[i + 1];

    // Check if cancelled
    if (queue.status === 'cancelled') {
      console.log('Bulk processing cancelled');
      break;
    }

    try {
      sermon.status = 'processing';
      queue.currentSermon = {
        index: sermon.index,
        title: sermon.title,
        audioFilename: sermon.audioFilename,
      };

      console.log(`\n--- Processing sermon ${sermon.index + 1}/${queue.totalSermons}: ${sermon.title} ---`);

      // 🚀 PREFETCH: Start downloading next sermon in background BEFORE processing current
      if (nextSermon && queue.status !== 'cancelled') {
        // Generate a temporary ID for prefetch (will be replaced with actual sermonId later)
        const prefetchId = `prefetch_${Date.now()}_${i + 1}`;
        console.log(`[PREFETCH] Starting download for next sermon: ${nextSermon.title}`);
        // Fire and forget - don't await
        prefetchAudioFile(nextSermon.audioUrl, prefetchId).catch(err => {
          console.log(`[PREFETCH] Warning - prefetch failed (will retry during processing): ${err.message}`);
        });
      }

      // Create sermon entry
      const sermonId = await storageService.createSermon({
        title: sermon.title,
        language: queue.language || 'en',
      });
      sermon.sermonId = sermonId;

      // Create job
      const jobId = await storageService.createJob(sermonId, 'bulk_sermon_sync');
      sermon.jobId = jobId;

      // Process the sermon with progress tracking
      await processSermonSyncFromUrlWithProgress(
        sermonId,
        jobId,
        sermon.audioUrl,
        sermon.sermonData,
        queue.language,
        (progress) => {
          sermon.progress = progress;
        }
      );

      sermon.status = 'completed';
      sermon.progress = 100;
      queue.successCount++;
      console.log(`✓ Sermon ${sermon.index + 1} completed successfully`);

    } catch (error) {
      console.error(`✗ Sermon ${sermon.index + 1} failed:`, error.message);
      sermon.status = 'failed';
      sermon.error = error.message;
      queue.failedCount++;
    }

    queue.processedCount++;
  }

  // Clear prefetch cache at the end
  prefetchCache.clear();

  queue.status = queue.status === 'cancelled' ? 'cancelled' : 'completed';
  queue.currentSermon = null;
  
  console.log(`\n=== BULK PROCESSING COMPLETE ===`);
  console.log(`Success: ${queue.successCount}, Failed: ${queue.failedCount}`);

  // Clean up old queues after 1 hour
  setTimeout(() => {
    bulkProcessingQueues.delete(bulkJobId);
  }, 60 * 60 * 1000);
}

/**
 * Process sermon sync from URL with progress callback
 */
async function processSermonSyncFromUrlWithProgress(sermonId, jobId, audioUrl, sermonData, language, onProgress) {
  const path = await import('path');
  
  try {
    await storageService.updateJob(jobId, { status: 'processing', progress: 5 });
    onProgress(5);
    console.log(`Audio URL: ${audioUrl}`);

    // Check if URL mode is supported (RunPod downloads directly from R2)
    const urlModeSupported = await whisperService.supportsUrlMode();
    
    if (urlModeSupported) {
      console.log('🚀 URL MODE: RunPod will download directly from R2');
      // Skip local download, process directly with URL
      await processSermonSync(sermonId, jobId, null, sermonData, language, audioUrl);
      onProgress(100);
      return;
    }

    // Fallback: Download audio file locally then upload to RunPod
    console.log('📤 UPLOAD MODE: Downloading locally then uploading to RunPod');
    console.log('Downloading audio file...');
    
    // Use prefetch system - if already downloaded by prefetch, returns immediately
    const localAudioPath = await getPrefetchedOrDownload(audioUrl, sermonId);

    console.log(`Downloaded to: ${localAudioPath}`);
    await storageService.updateJob(jobId, { progress: 15 });
    onProgress(15);

    // Process using existing function
    await processSermonSync(sermonId, jobId, localAudioPath, sermonData, language);

    // Cleanup downloaded file
    try {
      await fs.unlink(localAudioPath);
    } catch (cleanupError) {
      console.warn('Failed to cleanup audio file:', cleanupError.message);
    }
    
    onProgress(100);
  } catch (error) {
    console.error('Sermon sync from URL failed:', error);
    await storageService.updateJob(jobId, {
      status: 'failed',
      error: error.message,
    });
    throw error;
  }
}

/**
 * Process sermon sync from URL - downloads audio first, then processes
 */
async function processSermonSyncFromUrl(sermonId, jobId, audioUrl, sermonData, language) {
  const path = await import('path');
  const https = await import('https');
  const http = await import('http');
  const { pipeline } = await import('stream/promises');
  const { createWriteStream } = await import('fs');
  
  try {
    await storageService.updateJob(jobId, { status: 'processing', progress: 5 });
    console.log('=== SERMON SYNC FROM URL ===');
    console.log(`Audio URL: ${audioUrl}`);

    // Step 1: Download audio file
    console.log('Step 1: Downloading audio file...');
    
    // Extract filename from URL
    const urlParts = new URL(audioUrl);
    const originalFilename = decodeURIComponent(urlParts.pathname.split('/').pop());
    const ext = path.default.extname(originalFilename) || '.m4a';
    const localAudioPath = path.default.join(process.cwd(), 'data', 'uploads', `${sermonId}${ext}`);
    
    // Ensure directory exists
    await fs.mkdir(path.default.dirname(localAudioPath), { recursive: true });
    
    // Download file
    const protocol = audioUrl.startsWith('https') ? https.default : http.default;
    
    await new Promise((resolve, reject) => {
      const file = createWriteStream(localAudioPath);
      
      protocol.get(audioUrl, (response) => {
        if (response.statusCode === 301 || response.statusCode === 302) {
          // Follow redirect
          protocol.get(response.headers.location, (redirectResponse) => {
            if (redirectResponse.statusCode !== 200) {
              reject(new Error(`Failed to download audio: HTTP ${redirectResponse.statusCode}`));
              return;
            }
            redirectResponse.pipe(file);
            file.on('finish', () => {
              file.close();
              resolve();
            });
          }).on('error', reject);
        } else if (response.statusCode !== 200) {
          reject(new Error(`Failed to download audio: HTTP ${response.statusCode}`));
        } else {
          response.pipe(file);
          file.on('finish', () => {
            file.close();
            resolve();
          });
        }
      }).on('error', reject);
    });

    console.log(`Downloaded to: ${localAudioPath}`);
    await storageService.updateJob(jobId, { progress: 15 });

    // Now process using the existing function
    await processSermonSync(sermonId, jobId, localAudioPath, sermonData, language);

    // Cleanup downloaded file after processing
    try {
      await fs.unlink(localAudioPath);
      console.log('Cleaned up downloaded audio file');
    } catch (cleanupError) {
      console.warn('Failed to cleanup audio file:', cleanupError.message);
    }
  } catch (error) {
    console.error('Sermon sync from URL failed:', error);
    await storageService.updateJob(jobId, {
      status: 'failed',
      error: error.message,
    });
    throw error;
  }
}

/**
 * Process sermon sync - matches WhisperX segments to sermon st spans
 * @param {string} sermonId - Sermon ID
 * @param {string} jobId - Job ID
 * @param {string|null} audioPath - Local audio path (null if using URL mode)
 * @param {object} sermonData - Sermon data
 * @param {string} language - Language code
 * @param {string|null} audioUrl - Remote audio URL for URL mode (optional)
 */
async function processSermonSync(sermonId, jobId, audioPath, sermonData, language, audioUrl = null) {
  try {
    await storageService.updateJob(jobId, { status: 'processing', progress: 10 });

    // Step 1: Parse sermon data to extract spans
    console.log('Step 1: Parsing sermon data...');
    const parsedSermon = parseSermonData(sermonData);
    console.log(`Parsed ${parsedSermon.spans.length} sentence spans from sermon`);
    await storageService.updateJob(jobId, { progress: 20 });

    let transcription;
    let duration = 0;
    let processedAudioPath = audioPath || audioUrl; // Use URL as path reference in URL mode

    // Check if using URL mode (RunPod downloads directly)
    if (audioUrl && !audioPath) {
      console.log('Step 2: Skipping local audio processing (URL mode)');
      await storageService.updateJob(jobId, { progress: 30 });
      
      // Step 3: Transcribe directly from URL
      console.log('Step 3: Transcribing audio with WhisperX (URL mode)...');
      transcription = await whisperService.transcribeFromUrl(audioUrl, language, {
        onProgress: async (progress) => {
          const transcriptionProgress = progress.progress || 0;
          const jobProgress = 30 + Math.round((transcriptionProgress / 100) * 40);
          console.log(`[PROGRESS] ${progress.stage}: ${progress.message || ''} (${transcriptionProgress}%)`);
          await storageService.updateJob(jobId, { progress: Math.min(70, jobProgress) });
        }
      });
      duration = transcription.duration || 0;
    } else {
      // Step 2: Process audio locally (upload mode)
      console.log('Step 2: Processing audio...');
      processedAudioPath = audioPath;
      
      // Check if audio needs conversion
      if (!audioPath.endsWith('.wav')) {
        // Skip VAD analysis when using Colab GPU (WhisperX has its own VAD)
        const skipAnalysis = !!process.env.COLAB_WHISPER_URL;
        const audioResult = await audioService.processAudio(audioPath, sermonId, { skipAnalysis });
        processedAudioPath = audioResult.audioPath;
        duration = audioResult.metadata?.duration || 0;
      } else {
        // Get duration from existing wav
        const metadata = await audioService.getAudioMetadata(audioPath);
        duration = metadata?.duration || 0;
      }
      await storageService.updateJob(jobId, { progress: 30 });

      // Step 3: Transcribe audio with WhisperX (chunked processing)
      console.log('Step 3: Transcribing audio with WhisperX (chunked processing)...');
      transcription = await whisperService.transcribe(processedAudioPath, language, {
        onProgress: async (progress) => {
          const transcriptionProgress = progress.progress || 0;
          const jobProgress = 30 + Math.round((transcriptionProgress / 100) * 40);
          console.log(`[PROGRESS] ${progress.stage}: ${progress.message || ''} (${transcriptionProgress}%)`);
          await storageService.updateJob(jobId, { progress: Math.min(70, jobProgress) });
        }
      });
    }
    
    console.log(`WhisperX produced ${transcription.segments?.length || 0} segments`);
    await storageService.updateJob(jobId, { progress: 70 });

    // Step 4: Match WhisperX segments to sermon spans
    console.log('Step 4: Matching segments to spans...');
    const syncedSpans = matchSegmentsToSpans(transcription.segments || [], parsedSermon.spans);
    const syncedCount = syncedSpans.filter(s => s.synced).length;
    console.log(`Matched ${syncedCount}/${parsedSermon.spans.length} spans`);
    await storageService.updateJob(jobId, { progress: 85 });

    // Step 5: Build final sync data
    console.log('Step 5: Building sync data...');
    
    // Create sections with synced spans
    const sections = parsedSermon.sections.map(section => ({
      paragraph: section.paragraph,
      isHeader: section.isHeader,
      content: section.content,
      spans: section.spans.map(span => {
        const synced = syncedSpans.find(s => s.id === span.id);
        return synced || { ...span, synced: false };
      }),
    }));

    const syncData = {
      sermonId,
      title: parsedSermon.title,
      dateCode: parsedSermon.dateCode,
      language: transcription.language || language,
      duration: duration || transcription.duration,
      // Sections with original HTML and synced spans
      sections,
      // Flat list of all synced spans for easy playback lookup
      spans: syncedSpans,
      stats: {
        totalSpans: parsedSermon.spans.length,
        syncedSpans: syncedCount,
        syncRate: Math.round((syncedCount / parsedSermon.spans.length) * 100),
      },
      createdAt: new Date().toISOString(),
    };

    // Save sync data locally
    const syncPath = await storageService.saveSyncData(sermonId, syncData);

    // Step 6: Upload to Cloudflare R2 for mobile app access
    console.log('Step 6: Uploading to R2 cloud storage...');
    let r2Result = null;
    if (r2Service.isAvailable()) {
      r2Result = await r2Service.uploadSermonSync(syncData);
      if (r2Result?.success) {
        console.log(`✅ Uploaded to R2: ${r2Result.publicUrl}`);
      }
    } else {
      console.log('⚠️ R2 not configured, skipping cloud upload');
    }

    // Update sermon
    await storageService.updateSermon(sermonId, {
      audioPath: processedAudioPath,
      syncPath,
      duration: syncData.duration,
      language: syncData.language,
      status: 'completed',
    });

    // Update job
    await storageService.updateJob(jobId, {
      status: 'completed',
      progress: 100,
      result: {
        sermonId,
        title: syncData.title,
        spanCount: syncData.spans.length,
        syncedCount,
        syncRate: syncData.stats.syncRate,
        r2Url: r2Result?.publicUrl || null,
      },
    });

    console.log('Sermon sync complete:', sermonId);
    console.log(`Sync rate: ${syncData.stats.syncRate}%`);
    if (r2Result?.publicUrl) {
      console.log(`R2 URL: ${r2Result.publicUrl}`);
    }
  } catch (error) {
    console.error('Sermon sync failed:', error);
    await storageService.updateJob(jobId, {
      status: 'failed',
      error: error.message,
    });
    throw error;
  }
}

// =============================================================================
// R2 CLOUD STORAGE ENDPOINTS
// =============================================================================

/**
 * GET /api/sync/r2/status
 * Check R2 connection status
 */
router.get(
  '/r2/status',
  asyncHandler(async (req, res) => {
    const isAvailable = r2Service.isAvailable();
    
    res.json({
      success: true,
      r2: {
        available: isAvailable,
        bucket: process.env.R2_BUCKET_NAME || null,
        publicUrl: process.env.R2_PUBLIC_URL || null,
      },
    });
  })
);

/**
 * GET /api/sync/r2/languages
 * List all available languages in R2 storage
 */
router.get(
  '/r2/languages',
  asyncHandler(async (req, res) => {
    const languages = await r2Service.listLanguages();
    
    res.json({
      success: true,
      languages,
    });
  })
);

/**
 * GET /api/sync/r2/sermons
 * List all synced sermons in R2 (optionally filtered by language)
 */
router.get(
  '/r2/sermons',
  asyncHandler(async (req, res) => {
    const { language } = req.query;
    const sermons = await r2Service.listSermons(language);
    
    res.json({
      success: true,
      count: sermons.length,
      sermons,
    });
  })
);

/**
 * GET /api/sync/r2/sermon/:language/:dateCode
 * Get specific sermon sync data from R2
 */
router.get(
  '/r2/sermon/:language/:dateCode',
  asyncHandler(async (req, res) => {
    const { language, dateCode } = req.params;
    const key = `${language}/${dateCode}.json`;
    
    const syncData = await r2Service.downloadSermonSync(key);
    
    if (!syncData) {
      return res.status(404).json({
        success: false,
        error: 'Sermon not found in R2 storage',
      });
    }

    res.json({
      success: true,
      syncData,
    });
  })
);

/**
 * POST /api/sync/r2/upload-existing
 * Upload an existing local sermon to R2
 */
router.post(
  '/r2/upload-existing/:sermonId',
  asyncHandler(async (req, res) => {
    const { sermonId } = req.params;
    
    // Load local sync data
    const syncData = await storageService.loadSyncData(sermonId);
    
    if (!syncData) {
      return res.status(404).json({
        success: false,
        error: 'Local sync data not found',
      });
    }

    // Upload to R2
    const r2Result = await r2Service.uploadSermonSync(syncData);
    
    if (!r2Result?.success) {
      return res.status(500).json({
        success: false,
        error: r2Result?.error || 'R2 upload failed',
      });
    }

    res.json({
      success: true,
      message: 'Sermon uploaded to R2',
      r2: r2Result,
    });
  })
);

/**
 * POST /api/sync/r2/upload-all
 * Upload all local sermons to R2
 */
router.post(
  '/r2/upload-all',
  asyncHandler(async (req, res) => {
    const sermons = await storageService.getSermons({ status: 'completed' });
    
    const results = {
      total: sermons.length,
      uploaded: 0,
      failed: 0,
      details: [],
    };

    for (const sermon of sermons) {
      try {
        const syncData = await storageService.loadSyncData(sermon.id);
        if (syncData) {
          const r2Result = await r2Service.uploadSermonSync(syncData);
          if (r2Result?.success) {
            results.uploaded++;
            results.details.push({
              sermonId: sermon.id,
              title: sermon.title,
              success: true,
              r2Url: r2Result.publicUrl,
            });
          } else {
            results.failed++;
            results.details.push({
              sermonId: sermon.id,
              title: sermon.title,
              success: false,
              error: r2Result?.error,
            });
          }
        }
      } catch (error) {
        results.failed++;
        results.details.push({
          sermonId: sermon.id,
          title: sermon.title,
          success: false,
          error: error.message,
        });
      }
    }

    res.json({
      success: true,
      message: `Uploaded ${results.uploaded}/${results.total} sermons to R2`,
      results,
    });
  })
);

/**
 * DELETE /api/sync/r2/sermon/:language/:dateCode
 * Delete sermon from R2
 */
router.delete(
  '/r2/sermon/:language/:dateCode',
  asyncHandler(async (req, res) => {
    const { language, dateCode } = req.params;
    const key = `${language}/${dateCode}.json`;
    
    const success = await r2Service.deleteSermon(key);
    
    res.json({
      success,
      message: success ? 'Sermon deleted from R2' : 'Failed to delete sermon',
    });
  })
);

export default router;
