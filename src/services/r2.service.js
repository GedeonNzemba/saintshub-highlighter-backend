import { S3Client, PutObjectCommand, GetObjectCommand, ListObjectsV2Command, DeleteObjectCommand, HeadObjectCommand } from '@aws-sdk/client-s3';
import { NodeHttpHandler } from '@smithy/node-http-handler';
import config from '../config/index.js';

/**
 * Cloudflare R2 Service
 * Handles cloud storage for synced sermon data
 */
class R2Service {
  constructor() {
    this.client = null;
    this.bucket = null;
    this.publicUrl = null;
    this.initialized = false;
    // Cache for sermon list (to avoid re-fetching on every request)
    this.sermonListCache = null;
    this.sermonListCacheTime = 0;
    this.CACHE_TTL = 5 * 60 * 1000; // 5 minutes
  }

  /**
   * Initialize R2 client with credentials
   */
  initialize() {
    if (this.initialized) return;

    const accessKeyId = process.env.R2_ACCESS_KEY_ID;
    const secretAccessKey = process.env.R2_SECRET_ACCESS_KEY;
    const endpoint = process.env.R2_ENDPOINT;
    this.bucket = process.env.R2_BUCKET_NAME;
    this.publicUrl = process.env.R2_PUBLIC_URL;

    if (!accessKeyId || !secretAccessKey || !endpoint || !this.bucket) {
      console.warn('⚠️ R2 credentials not configured. Cloud storage disabled.');
      console.warn('   Set R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT, R2_BUCKET_NAME in .env');
      return;
    }

    // Configure with increased socket limits and timeout
    // This prevents "socket usage at capacity" warnings
    this.client = new S3Client({
      region: 'auto',
      endpoint,
      credentials: {
        accessKeyId,
        secretAccessKey,
      },
      requestHandler: new NodeHttpHandler({
        connectionTimeout: 30000, // 30 seconds
        socketTimeout: 60000, // 60 seconds
        httpAgent: {
          maxSockets: 200, // Increased from default 50
        },
        httpsAgent: {
          maxSockets: 200, // Increased from default 50
        },
      }),
    });

    this.initialized = true;
    console.log('✅ R2 cloud storage initialized');
    console.log(`   Bucket: ${this.bucket}`);
    console.log(`   Public URL: ${this.publicUrl}`);
    console.log(`   Max sockets: 200 (prevents connection queueing)`);
  }

  /**
   * Check if R2 is available
   */
  isAvailable() {
    return this.initialized && this.client !== null;
  }

  /**
   * Get the storage key for a sermon
   * Format: {Language}/{dateCode}.json
   */
  getSermonKey(language, dateCode, title) {
    // Map language code to full name for folder structure
    const languageNames = {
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

    const languageFolder = languageNames[language] || language || 'Unknown';
    
    // Use dateCode as filename (e.g., "47-0412" or "FRN47-0412")
    const filename = dateCode || title?.replace(/[^a-zA-Z0-9-_]/g, '_') || 'untitled';
    
    return `${languageFolder}/${filename}.json`;
  }

  /**
   * Upload sermon sync data to R2
   * @param {object} syncData - Sermon sync data
   * @returns {Promise<object>} Upload result with URL
   */
  async uploadSermonSync(syncData) {
    if (!this.isAvailable()) {
      console.warn('R2 not available, skipping cloud upload');
      return null;
    }

    try {
      const key = this.getSermonKey(syncData.language, syncData.dateCode, syncData.title);
      
      // Add metadata for easier querying
      const dataToUpload = {
        ...syncData,
        r2Key: key,
        uploadedAt: new Date().toISOString(),
      };

      const command = new PutObjectCommand({
        Bucket: this.bucket,
        Key: key,
        Body: JSON.stringify(dataToUpload, null, 2),
        ContentType: 'application/json',
        Metadata: {
          'sermon-id': syncData.sermonId || '',
          'language': syncData.language || '',
          'date-code': syncData.dateCode || '',
          'title': encodeURIComponent(syncData.title || ''),
        },
      });

      await this.client.send(command);

      const publicUrl = `${this.publicUrl}/${key}`;
      
      // Invalidate cache since we added a new sermon
      this.invalidateCache();
      
      console.log(`✅ Uploaded to R2: ${key}`);
      console.log(`   Public URL: ${publicUrl}`);

      return {
        success: true,
        key,
        publicUrl,
        bucket: this.bucket,
      };
    } catch (error) {
      console.error('❌ R2 upload failed:', error.message);
      return {
        success: false,
        error: error.message,
      };
    }
  }

  /**
   * Download sermon sync data from R2
   * @param {string} key - Storage key (e.g., "French/FRN47-0412.json")
   * @returns {Promise<object>} Sermon sync data
   */
  async downloadSermonSync(key) {
    if (!this.isAvailable()) {
      throw new Error('R2 not available');
    }

    try {
      const command = new GetObjectCommand({
        Bucket: this.bucket,
        Key: key,
      });

      const response = await this.client.send(command);
      const bodyString = await response.Body.transformToString();
      
      return JSON.parse(bodyString);
    } catch (error) {
      if (error.name === 'NoSuchKey') {
        return null;
      }
      throw error;
    }
  }

  /**
   * Check if a sermon exists in R2
   * @param {string} language - Language code
   * @param {string} dateCode - Sermon date code
   * @returns {Promise<boolean>}
   */
  async sermonExists(language, dateCode) {
    if (!this.isAvailable()) return false;

    try {
      const key = this.getSermonKey(language, dateCode);
      
      const command = new HeadObjectCommand({
        Bucket: this.bucket,
        Key: key,
      });

      await this.client.send(command);
      return true;
    } catch (error) {
      if (error.name === 'NotFound' || error.$metadata?.httpStatusCode === 404) {
        return false;
      }
      throw error;
    }
  }

  /**
   * List all synced sermons in R2 (with optimized pagination)
   * Only fetches metadata for the requested page, not all items
   * @param {string} languageFilter - Optional language folder to filter by
   * @param {object} options - { limit, offset } for pagination
   * @returns {Promise<object>} { sermons: Array, total: number, hasMore: boolean }
   */
  async listSermons(languageFilter = null, options = {}) {
    if (!this.isAvailable()) {
      return { sermons: [], total: 0, hasMore: false };
    }

    const { limit = 50, offset = 0 } = options;
    const cacheKey = `sermons_keys_${languageFilter || 'all'}`;
    const now = Date.now();

    // Step 1: Get list of all keys (cached for 10 minutes)
    let allSermonKeys = [];
    if (this.sermonListCache && this.sermonListCache[cacheKey]) {
      const cached = this.sermonListCache[cacheKey];
      if (now - cached.timestamp < this.CACHE_TTL) {
        console.log(`✅ Cache hit for keys (${cached.keys.length} items)`);
        allSermonKeys = cached.keys;
      }
    }

    // If not cached, fetch all keys
    if (allSermonKeys.length === 0) {
      console.log(`📥 Listing sermon keys from R2 (language: ${languageFilter || 'all'})...`);
      let continuationToken = null;

      do {
        const command = new ListObjectsV2Command({
          Bucket: this.bucket,
          Prefix: languageFilter ? `${languageFilter}/` : '',
          ContinuationToken: continuationToken,
        });

        const response = await this.client.send(command);

        for (const obj of response.Contents || []) {
          if (obj.Key.endsWith('.json')) {
            const parts = obj.Key.replace('.json', '').split('/');
            const language = parts[0];
            const dateCode = parts[1];

            allSermonKeys.push({
              key: obj.Key,
              language,
              dateCode,
              size: obj.Size,
              lastModified: obj.LastModified,
              publicUrl: `${this.publicUrl}/${obj.Key}`,
            });
          }
        }

        continuationToken = response.NextContinuationToken;
      } while (continuationToken);

      console.log(`✅ Listed ${allSermonKeys.length} sermon keys`);

      // Cache the keys
      if (!this.sermonListCache) {
        this.sermonListCache = {};
      }
      this.sermonListCache[cacheKey] = {
        keys: allSermonKeys,
        timestamp: now,
      };
    }

    // Step 2: Paginate the keys first
    const requestedKeys = allSermonKeys.slice(offset, offset + limit);
    
    if (requestedKeys.length === 0) {
      return {
        sermons: [],
        total: allSermonKeys.length,
        hasMore: false,
        limit,
        offset,
      };
    }

    console.log(`📄 Fetching metadata for ${requestedKeys.length} sermons (${offset + 1}-${offset + requestedKeys.length} of ${allSermonKeys.length})...`);

    // Step 3: Fetch metadata ONLY for the requested page (batched)
    const BATCH_SIZE = 50;
    const sermonsWithTitles = [];
    
    for (let i = 0; i < requestedKeys.length; i += BATCH_SIZE) {
      const batch = requestedKeys.slice(i, i + BATCH_SIZE);
      
      await Promise.all(
        batch.map(async (sermon) => {
          try {
            const headCommand = new HeadObjectCommand({
              Bucket: this.bucket,
              Key: sermon.key,
            });
            const headResponse = await this.client.send(headCommand);
            
            // Get title from metadata or fallback to dateCode
            sermon.title = headResponse.Metadata?.title 
              ? decodeURIComponent(headResponse.Metadata.title)
              : sermon.dateCode;
          } catch (error) {
            console.warn(`Failed to fetch metadata for ${sermon.key}:`, error.message);
            sermon.title = sermon.dateCode;
          }
          
          sermonsWithTitles.push(sermon);
        })
      );
    }

    console.log(`✅ Fetched ${sermonsWithTitles.length} sermon titles`);

    const hasMore = (offset + limit) < allSermonKeys.length;
    
    return {
      sermons: sermonsWithTitles,
      total: allSermonKeys.length,
      hasMore,
      limit,
      offset,
    };
  }

  /**
   * Invalidate sermon list cache
   */
  invalidateCache(languageFilter = null) {
    if (languageFilter) {
      const cacheKey = `sermons_${languageFilter}`;
      delete this.sermonListCache?.[cacheKey];
      console.log(`🗑️ Cache invalidated: ${cacheKey}`);
    } else {
      this.sermonListCache = null;
      console.log('🗑️ All sermon list cache invalidated');
    }
  }

  /**
   * List all available languages (folders) in R2
   * @returns {Promise<Array>} List of language folders
   */
  async listLanguages() {
    if (!this.isAvailable()) {
      return [];
    }

    try {
      const command = new ListObjectsV2Command({
        Bucket: this.bucket,
        Delimiter: '/',
      });

      const response = await this.client.send(command);
      
      const languages = (response.CommonPrefixes || []).map(prefix => {
        const folder = prefix.Prefix.replace('/', '');
        return folder;
      });

      return languages;
    } catch (error) {
      console.error('❌ R2 list languages failed:', error.message);
      return [];
    }
  }

  /**
   * Delete sermon from R2
   * @param {string} key - Storage key
   * @returns {Promise<boolean>}
   */
  async deleteSermon(key) {
    if (!this.isAvailable()) {
      return false;
    }

    try {
      const command = new DeleteObjectCommand({
        Bucket: this.bucket,
        Key: key,
      });

      await this.client.send(command);
      
      // Invalidate cache since we deleted a sermon
      this.invalidateCache();
      
      console.log(`✅ Deleted from R2: ${key}`);
      return true;
    } catch (error) {
      console.error('❌ R2 delete failed:', error.message);
      return false;
    }
  }

  /**
   * Get public URL for a sermon
   * @param {string} language - Language code
   * @param {string} dateCode - Sermon date code
   * @returns {string} Public URL
   */
  getPublicUrl(language, dateCode) {
    const key = this.getSermonKey(language, dateCode);
    return `${this.publicUrl}/${key}`;
  }
}

// Export singleton instance
const r2Service = new R2Service();

// Initialize on module load
r2Service.initialize();

export default r2Service;
