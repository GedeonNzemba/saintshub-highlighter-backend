import express from 'express';
import { asyncHandler } from '../middleware/error.js';
import { S3Client, ListObjectsV2Command, PutObjectCommand, DeleteObjectCommand } from '@aws-sdk/client-s3';
import fetch from 'node-fetch';
import multer from 'multer';

const router = express.Router();

// Configure multer for file uploads (memory storage for direct R2 upload)
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 500 * 1024 * 1024, // 500MB max
  },
  fileFilter: (req, file, cb) => {
    // Only allow audio files
    if (file.mimetype.startsWith('audio/') || 
        file.originalname.match(/\.(m4a|mp3|wav|ogg|flac|aac)$/i)) {
      cb(null, true);
    } else {
      cb(new Error('Only audio files are allowed'));
    }
  },
});

// Language code to folder name mapping
const languageFolderMap = {
  'af': 'Afrikaans', 'am': 'Amharic', 'ar': 'Arabic', 'hy': 'Armenian',
  'tw': 'Asante Twi', 'bem': 'Bemba', 'bn': 'Bengali', 'ceb': 'Cebuano',
  'ny': 'Chichewa', 'zh': 'Chinese Simplified', 'zh-TW': 'Chinese Traditional',
  'ht': 'Haitian Creole', 'ctd': 'Tedim Chin', 'tum': 'Chitumbuka',
  'cs': 'Czech', 'nl': 'Dutch', 'vmw': 'Emakhuwa', 'en': 'English',
  'ee': 'Ewe', 'fi': 'Finnish', 'fon': 'Fon', 'fr': 'French',
  'fa': 'Farsi', 'de': 'German', 'hz': 'Herero', 'hil': 'Hiligaynon',
  'hi': 'Hindi', 'hu': 'Hungarian', 'id': 'Indonesian', 'it': 'Italian',
  'ja': 'Japanese', 'kqe': 'Kaonde', 'km': 'Khmer', 'rw': 'Kinyarwanda',
  'rn': 'Kirundi', 'kg': 'Kikongo-kituba', 'kya': 'Kyangonde', 'lv': 'Latvian',
  'ln': 'Lingala', 'lt': 'Lithuanian', 'loz': 'Lozi', 'lu': 'Ciluba',
  'lg': 'Luganda', 'lue': 'Luvale', 'mg': 'Malagasy', 'ml': 'Malayalam',
  'mr': 'Marathi', 'nd': 'Ndebele', 'ne': 'Nepali', 'no': 'Norwegian',
  'nso': 'Northern Sotho', 'or': 'Oriya', 'om': 'Oromo', 'kj': 'Oshikwanyama',
  'pl': 'Polish', 'pt': 'Portuguese', 'pa': 'Punjabi', 'ro': 'Romanian',
  'ru': 'Russian', 'sn': 'Shona', 'es': 'Spanish', 'st': 'South Sotho',
  'ss': 'Siswati', 'sw': 'Kiswahili', 'sv': 'Swedish', 'tl': 'Tagalog',
  'ta': 'Tamil', 'te': 'Telugu', 'to': 'Chitonga', 'ts': 'Xitsonga',
  've': 'Tshivenda', 'tn': 'Tswana', 'tr': 'Turkish', 'uk': 'Ukrainian',
  'ur': 'Urdu', 'vi': 'Vietnamese', 'xh': 'Xhosa', 'zu': 'Zulu',
};

// Initialize R2 client for audio bucket
let audioR2Client = null;

async function getAudioR2Client() {
  if (!audioR2Client) {
    const accessKeyId = process.env.R2_ACCESS_KEY_ID;
    const secretAccessKey = process.env.R2_SECRET_ACCESS_KEY;
    const endpoint = process.env.R2_ENDPOINT;

    if (!accessKeyId || !secretAccessKey || !endpoint) {
      throw new Error('R2 credentials not configured');
    }

    // Import NodeHttpHandler dynamically
    const { NodeHttpHandler } = await import('@smithy/node-http-handler');

    audioR2Client = new S3Client({
      region: 'auto',
      endpoint,
      credentials: {
        accessKeyId,
        secretAccessKey,
      },
      requestHandler: new NodeHttpHandler({
        connectionTimeout: 30000,
        socketTimeout: 60000,
        httpAgent: {
          maxSockets: 200,
        },
        httpsAgent: {
          maxSockets: 200,
        },
      }),
    });
  }
  return audioR2Client;
}

/**
 * GET /api/sermon/languages
 * Get all available languages
 */
router.get(
  '/languages',
  asyncHandler(async (req, res) => {
    res.json({
      success: true,
      languages: languageFolderMap,
    });
  })
);

/**
 * GET /api/sermon/audio-files/:languageCode
 * List all audio files for a language from R2 sermon-audios bucket
 */
router.get(
  '/audio-files/:languageCode',
  asyncHandler(async (req, res) => {
    const { languageCode } = req.params;
    const folderName = languageFolderMap[languageCode];

    if (!folderName) {
      return res.status(400).json({
        success: false,
        error: `Unknown language code: ${languageCode}`,
      });
    }

    try {
      const client = await getAudioR2Client();
      const bucketName = process.env.R2_AUDIO_BUCKET_NAME || 'sermon-audios';
      const publicUrl = process.env.R2_AUDIO_PUBLIC_URL || 'https://pub-b5c8e4be814a463198b751671cd257ec.r2.dev';

      const audioFiles = [];
      let continuationToken = null;

      do {
        const command = new ListObjectsV2Command({
          Bucket: bucketName,
          Prefix: `${folderName}/`,
          ContinuationToken: continuationToken,
        });

        const response = await client.send(command);

        for (const obj of response.Contents || []) {
          // Only include audio files
          if (obj.Key.match(/\.(m4a|mp3|wav|ogg|flac)$/i)) {
            const filename = obj.Key.split('/').pop();
            const reference = extractSermonReference(filename);

            audioFiles.push({
              key: obj.Key,
              filename,
              reference,
              size: obj.Size,
              lastModified: obj.LastModified,
              url: `${publicUrl}/${encodeURIComponent(obj.Key).replace(/%2F/g, '/')}`,
            });
          }
        }

        continuationToken = response.NextContinuationToken;
      } while (continuationToken);

      // Sort by filename
      audioFiles.sort((a, b) => a.filename.localeCompare(b.filename));

      res.json({
        success: true,
        language: languageCode,
        folder: folderName,
        count: audioFiles.length,
        audioFiles,
      });
    } catch (error) {
      console.error('Error listing audio files:', error);
      res.status(500).json({
        success: false,
        error: `Failed to list audio files: ${error.message}`,
      });
    }
  })
);

/**
 * Extract sermon reference from filename
 * Handles various formats:
 * - FRN47-0412 Faith Is... → 47-0412
 * - AFR47-0412 Faith Is... → 47-0412
 * - 47-0412 Faith Is... → 47-0412
 * - 47-1100X Fellowship... → 47-1100X
 * - GER47-0412E Faith Is... → 47-0412E
 * 
 * Pattern: \d{2}-\d{4}[A-Z]{0,2} (2 digits, hyphen, 4 digits, optional 1-2 letter suffix)
 */
function extractSermonReference(filename) {
  // Match pattern: 2 digits, hyphen, 4 digits, optional 1-2 letters
  const match = filename.match(/(\d{2}-\d{4}[A-Z]{0,2})/i);
  return match ? match[1].toUpperCase() : null;
}

/**
 * GET /api/sermon/audio-url/:languageFolder/:reference
 * Find audio URL for a sermon by language folder and reference
 * Example: /api/sermon/audio-url/French/47-0412 or /api/sermon/audio-url/fr/47-0412
 * Accepts both language code (fr) and folder name (French)
 */
router.get(
  '/audio-url/:languageFolder/:reference',
  asyncHandler(async (req, res) => {
    let { languageFolder, reference } = req.params;
    const normalizedRef = reference.toUpperCase();

    // Map language code to folder name if needed (fr -> French)
    if (languageFolderMap[languageFolder]) {
      languageFolder = languageFolderMap[languageFolder];
    }

    try {
      const client = await getAudioR2Client();
      const bucketName = process.env.R2_AUDIO_BUCKET_NAME || 'sermon-audios';
      const publicUrl = process.env.R2_AUDIO_PUBLIC_URL || 'https://pub-b5c8e4be814a463198b751671cd257ec.r2.dev';

      // List files in the language folder
      const command = new ListObjectsV2Command({
        Bucket: bucketName,
        Prefix: `${languageFolder}/`,
      });

      const response = await client.send(command);
      
      // Find the audio file matching the reference
      let audioFile = null;
      for (const obj of response.Contents || []) {
        if (obj.Key.match(/\.(m4a|mp3|wav|ogg|flac)$/i)) {
          const filename = obj.Key.split('/').pop();
          const fileRef = extractSermonReference(filename);
          
          if (fileRef && fileRef.toUpperCase() === normalizedRef) {
            audioFile = {
              key: obj.Key,
              filename,
              reference: fileRef,
              url: `${publicUrl}/${encodeURIComponent(obj.Key).replace(/%2F/g, '/')}`,
            };
            break;
          }
        }
      }

      if (!audioFile) {
        return res.status(404).json({
          success: false,
          error: `Audio not found for reference ${reference} in ${languageFolder}`,
        });
      }

      res.json({
        success: true,
        ...audioFile,
      });
    } catch (error) {
      console.error('Error finding audio:', error);
      res.status(500).json({
        success: false,
        error: `Failed to find audio: ${error.message}`,
      });
    }
  })
);

// Initialize R2 client for sync bucket (processed sermons)
let syncR2Client = null;

async function getSyncR2Client() {
  if (!syncR2Client) {
    const accessKeyId = process.env.R2_ACCESS_KEY_ID;
    const secretAccessKey = process.env.R2_SECRET_ACCESS_KEY;
    const endpoint = process.env.R2_ENDPOINT;

    if (!accessKeyId || !secretAccessKey || !endpoint) {
      throw new Error('R2 credentials not configured');
    }

    // Import NodeHttpHandler dynamically
    const { NodeHttpHandler } = await import('@smithy/node-http-handler');

    syncR2Client = new S3Client({
      region: 'auto',
      endpoint,
      credentials: {
        accessKeyId,
        secretAccessKey,
      },
      requestHandler: new NodeHttpHandler({
        connectionTimeout: 30000,
        socketTimeout: 60000,
        httpAgent: {
          maxSockets: 200,
        },
        httpsAgent: {
          maxSockets: 200,
        },
      }),
    });
  }
  return syncR2Client;
}

/**
 * GET /api/sermon/processed/:languageCode
 * Get list of already processed (synced) sermons for a language
 * Returns the references of sermons that have been processed
 */
router.get(
  '/processed/:languageCode',
  asyncHandler(async (req, res) => {
    const { languageCode } = req.params;
    
    // Convert language code to folder name (same as audio bucket structure)
    const folderName = languageFolderMap[languageCode];
    if (!folderName) {
      return res.status(400).json({
        success: false,
        error: `Unknown language code: ${languageCode}`,
      });
    }
    
    try {
      const client = await getSyncR2Client();
      const bucketName = process.env.R2_BUCKET_NAME || 'saintshubapp-transcribed-sermons';

      const processedSermons = [];
      let continuationToken = null;

      do {
        const command = new ListObjectsV2Command({
          Bucket: bucketName,
          Prefix: `${folderName}/`,
          ContinuationToken: continuationToken,
        });

        const response = await client.send(command);

        for (const obj of response.Contents || []) {
          if (obj.Key.endsWith('.json')) {
            // Extract the sermon reference from the key (e.g., "en/47-0412.json" -> "47-0412")
            const filename = obj.Key.split('/').pop();
            const reference = filename.replace('.json', '').toUpperCase();

            processedSermons.push({
              key: obj.Key,
              reference,
              lastModified: obj.LastModified,
              size: obj.Size,
            });
          }
        }

        continuationToken = response.NextContinuationToken;
      } while (continuationToken);

      // Create a Set of processed references for easy lookup
      const processedReferences = processedSermons.map(s => s.reference);

      res.json({
        success: true,
        language: languageCode,
        count: processedSermons.length,
        processedReferences,
        processedSermons,
      });
    } catch (error) {
      console.error('Error listing processed sermons:', error);
      res.status(500).json({
        success: false,
        error: `Failed to list processed sermons: ${error.message}`,
      });
    }
  })
);

/**
 * POST /api/sermon/all-sermons
 * Proxy to branham.org API to get all sermons for a language
 */
router.post(
  '/all-sermons',
  asyncHandler(async (req, res) => {
    const { language } = req.body;

    if (!language) {
      return res.status(400).json({
        success: false,
        error: 'Language is required',
      });
    }

    try {
      const response = await fetch('https://table.branham.org/rest/index/allSermons', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ Language: language }),
      });

      if (!response.ok) {
        throw new Error(`API responded with status ${response.status}`);
      }

      const data = await response.json();

      if (data.Status !== 'Successful') {
        throw new Error(data.Message || 'API request failed');
      }

      res.json({
        success: true,
        language,
        sermons: data.Result?.Sermons || [],
      });
    } catch (error) {
      console.error('Error fetching all sermons:', error);
      res.status(500).json({
        success: false,
        error: `Failed to fetch sermons: ${error.message}`,
      });
    }
  })
);

/**
 * POST /api/sermon/sermon-data
 * Proxy to branham.org API to get sermon data
 */
router.post(
  '/sermon-data',
  asyncHandler(async (req, res) => {
    const { language, sermonProductIdentityId } = req.body;

    if (!language || sermonProductIdentityId === undefined) {
      return res.status(400).json({
        success: false,
        error: 'Language and sermonProductIdentityId are required',
      });
    }

    try {
      const response = await fetch('https://table.branham.org/rest/sermons/sermonRequest', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          Language: language,
          SermonProductIdentityId: sermonProductIdentityId,
          GetAllContent: true,
          HighlightQuery: null,
        }),
      });

      if (!response.ok) {
        throw new Error(`API responded with status ${response.status}`);
      }

      const data = await response.json();

      if (data.Status !== 'Successful') {
        throw new Error(data.Message || 'API request failed');
      }

      res.json({
        success: true,
        sermonData: data,
      });
    } catch (error) {
      console.error('Error fetching sermon data:', error);
      res.status(500).json({
        success: false,
        error: `Failed to fetch sermon data: ${error.message}`,
      });
    }
  })
);

/**
 * POST /api/sermon/find-sermon
 * Find sermon by reference number in a language
 */
router.post(
  '/find-sermon',
  asyncHandler(async (req, res) => {
    const { language, reference } = req.body;

    if (!language || !reference) {
      return res.status(400).json({
        success: false,
        error: 'Language and reference are required',
      });
    }

    try {
      // First get all sermons for the language
      const allSermonsResponse = await fetch('https://table.branham.org/rest/index/allSermons', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ Language: language }),
      });

      if (!allSermonsResponse.ok) {
        throw new Error(`API responded with status ${allSermonsResponse.status}`);
      }

      const allSermonsData = await allSermonsResponse.json();

      if (allSermonsData.Status !== 'Successful') {
        throw new Error(allSermonsData.Message || 'API request failed');
      }

      const sermons = allSermonsData.Result?.Sermons || [];

      // Find sermon by reference (p field)
      // Reference might be like "47-0412" or "47-0412E"
      // Need to match flexibly
      const normalizedRef = reference.toUpperCase().replace(/[^0-9A-Z-]/g, '');
      
      let matchedSermon = sermons.find(s => {
        const sermonRef = (s.p || '').toUpperCase().replace(/[^0-9A-Z-]/g, '');
        return sermonRef === normalizedRef;
      });

      // If exact match not found, try partial match (without suffix)
      if (!matchedSermon) {
        const baseRef = normalizedRef.replace(/[A-Z]+$/, ''); // Remove letter suffix
        matchedSermon = sermons.find(s => {
          const sermonRef = (s.p || '').toUpperCase().replace(/[^0-9A-Z-]/g, '');
          const sermonBaseRef = sermonRef.replace(/[A-Z]+$/, '');
          return sermonBaseRef === baseRef;
        });
      }

      if (!matchedSermon) {
        return res.status(404).json({
          success: false,
          error: `Sermon with reference "${reference}" not found in ${language} language. Please check the sermon reference.`,
          searchedReference: normalizedRef,
          availableCount: sermons.length,
        });
      }

      res.json({
        success: true,
        sermon: {
          id: matchedSermon.i,
          reference: matchedSermon.p,
          title: matchedSermon.t,
          paragraphCount: matchedSermon.c,
          minutes: matchedSermon.m,
        },
      });
    } catch (error) {
      console.error('Error finding sermon:', error);
      res.status(500).json({
        success: false,
        error: `Failed to find sermon: ${error.message}`,
      });
    }
  })
);

/**
 * POST /api/sermon/get-sermon-by-audio
 * Get sermon data from audio filename
 * Combines: extract reference → find sermon ID → fetch sermon data
 */
router.post(
  '/get-sermon-by-audio',
  asyncHandler(async (req, res) => {
    const { language, audioFilename } = req.body;

    if (!language || !audioFilename) {
      return res.status(400).json({
        success: false,
        error: 'Language and audioFilename are required',
      });
    }

    try {
      // Step 1: Extract reference from filename
      const reference = extractSermonReference(audioFilename);

      if (!reference) {
        return res.status(400).json({
          success: false,
          error: `Could not extract sermon reference from filename "${audioFilename}". Expected format like "47-0412" somewhere in the filename.`,
        });
      }

      console.log(`Extracted reference "${reference}" from "${audioFilename}"`);

      // Step 2: Get all sermons for the language
      const allSermonsResponse = await fetch('https://table.branham.org/rest/index/allSermons', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ Language: language }),
      });

      if (!allSermonsResponse.ok) {
        throw new Error(`Failed to fetch sermon list (status ${allSermonsResponse.status})`);
      }

      const allSermonsData = await allSermonsResponse.json();

      if (allSermonsData.Status !== 'Successful') {
        throw new Error(allSermonsData.Message || 'Failed to fetch sermon list');
      }

      const sermons = allSermonsData.Result?.Sermons || [];

      // Step 3: Find matching sermon
      const normalizedRef = reference.toUpperCase();
      
      let matchedSermon = sermons.find(s => {
        const sermonRef = (s.p || '').toUpperCase();
        return sermonRef === normalizedRef;
      });

      // Try without suffix if exact match not found
      if (!matchedSermon) {
        const baseRef = normalizedRef.replace(/[A-Z]+$/, '');
        matchedSermon = sermons.find(s => {
          const sermonRef = (s.p || '').toUpperCase();
          const sermonBaseRef = sermonRef.replace(/[A-Z]+$/, '');
          return sermonBaseRef === baseRef;
        });
      }

      if (!matchedSermon) {
        return res.status(404).json({
          success: false,
          error: `Sermon with reference "${reference}" not found in ${language} language. The audio file might not have a matching sermon text available.`,
          extractedReference: reference,
          totalSermonsInLanguage: sermons.length,
        });
      }

      console.log(`Found sermon: ${matchedSermon.t} (ID: ${matchedSermon.i})`);

      // Step 4: Fetch full sermon data
      const sermonDataResponse = await fetch('https://table.branham.org/rest/sermons/sermonRequest', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          Language: language,
          SermonProductIdentityId: matchedSermon.i,
          GetAllContent: true,
          HighlightQuery: null,
        }),
      });

      if (!sermonDataResponse.ok) {
        throw new Error(`Failed to fetch sermon data (status ${sermonDataResponse.status})`);
      }

      const sermonData = await sermonDataResponse.json();

      if (sermonData.Status !== 'Successful') {
        throw new Error(sermonData.Message || 'Failed to fetch sermon data');
      }

      res.json({
        success: true,
        extractedReference: reference,
        sermonInfo: {
          id: matchedSermon.i,
          reference: matchedSermon.p,
          title: matchedSermon.t,
          paragraphCount: matchedSermon.c,
          minutes: matchedSermon.m,
        },
        sermonData,
      });
    } catch (error) {
      console.error('Error getting sermon by audio:', error);
      res.status(500).json({
        success: false,
        error: error.message,
      });
    }
  })
);

/**
 * POST /api/sermon/upload-audio
 * Upload audio files to R2 sermon-audios bucket
 * Accepts multiple files at once
 */
router.post(
  '/upload-audio',
  upload.array('audioFiles', 200), // Max 200 files at once
  asyncHandler(async (req, res) => {
    const { languageCode } = req.body;
    
    if (!languageCode) {
      return res.status(400).json({
        success: false,
        error: 'Language code is required',
      });
    }

    const folderName = languageFolderMap[languageCode];
    if (!folderName) {
      return res.status(400).json({
        success: false,
        error: `Unknown language code: ${languageCode}`,
      });
    }

    if (!req.files || req.files.length === 0) {
      return res.status(400).json({
        success: false,
        error: 'No audio files provided',
      });
    }

    try {
      const client = await getAudioR2Client();
      const bucketName = process.env.R2_AUDIO_BUCKET_NAME || 'sermon-audios';
      const publicUrl = process.env.R2_AUDIO_PUBLIC_URL || 'https://pub-b5c8e4be814a463198b751671cd257ec.r2.dev';

      const results = [];
      const errors = [];

      for (const file of req.files) {
        try {
          const key = `${folderName}/${file.originalname}`;
          
          // Determine content type
          let contentType = file.mimetype;
          if (file.originalname.endsWith('.m4a')) {
            contentType = 'audio/mp4';
          } else if (file.originalname.endsWith('.mp3')) {
            contentType = 'audio/mpeg';
          }

          const command = new PutObjectCommand({
            Bucket: bucketName,
            Key: key,
            Body: file.buffer,
            ContentType: contentType,
          });

          await client.send(command);

          results.push({
            filename: file.originalname,
            key,
            size: file.size,
            url: `${publicUrl}/${encodeURIComponent(key).replace(/%2F/g, '/')}`,
          });
        } catch (uploadError) {
          errors.push({
            filename: file.originalname,
            error: uploadError.message,
          });
        }
      }

      res.json({
        success: true,
        language: languageCode,
        folder: folderName,
        uploaded: results.length,
        failed: errors.length,
        results,
        errors: errors.length > 0 ? errors : undefined,
      });
    } catch (error) {
      console.error('Error uploading audio files:', error);
      res.status(500).json({
        success: false,
        error: `Failed to upload audio files: ${error.message}`,
      });
    }
  })
);

/**
 * DELETE /api/sermon/delete-audio
 * Delete an audio file from R2 sermon-audios bucket
 */
router.delete(
  '/delete-audio',
  asyncHandler(async (req, res) => {
    const { key } = req.body;
    
    if (!key) {
      return res.status(400).json({
        success: false,
        error: 'File key is required',
      });
    }

    try {
      const client = await getAudioR2Client();
      const bucketName = process.env.R2_AUDIO_BUCKET_NAME || 'sermon-audios';

      const command = new DeleteObjectCommand({
        Bucket: bucketName,
        Key: key,
      });

      await client.send(command);

      res.json({
        success: true,
        message: `Deleted: ${key}`,
      });
    } catch (error) {
      console.error('Error deleting audio file:', error);
      res.status(500).json({
        success: false,
        error: `Failed to delete audio file: ${error.message}`,
      });
    }
  })
);

export default router;
