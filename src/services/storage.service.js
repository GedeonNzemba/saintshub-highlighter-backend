import fs from 'fs/promises';
import path from 'path';
import { v4 as uuidv4 } from 'uuid';
import Database from 'better-sqlite3';
import config from '../config/index.js';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/**
 * Storage Service
 * Handles data persistence for sermons, sync data, and metadata
 */
class StorageService {
  constructor() {
    this.dbPath = path.join(config.paths.root, 'data', 'database.sqlite');
    this.db = null;
    this.initialize();
  }

  /**
   * Initialize database
   */
  async initialize() {
    try {
      // Ensure database directory exists
      await fs.mkdir(path.dirname(this.dbPath), { recursive: true });

      this.db = new Database(this.dbPath);

      // Create tables
      this.db.exec(`
        CREATE TABLE IF NOT EXISTS sermons (
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL,
          language TEXT,
          audio_path TEXT,
          text_path TEXT,
          sync_path TEXT,
          duration REAL,
          created_at TEXT DEFAULT CURRENT_TIMESTAMP,
          updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
          status TEXT DEFAULT 'pending'
        );

        CREATE TABLE IF NOT EXISTS processing_jobs (
          id TEXT PRIMARY KEY,
          sermon_id TEXT,
          type TEXT NOT NULL,
          status TEXT DEFAULT 'pending',
          progress INTEGER DEFAULT 0,
          result TEXT,
          error TEXT,
          created_at TEXT DEFAULT CURRENT_TIMESTAMP,
          completed_at TEXT,
          FOREIGN KEY (sermon_id) REFERENCES sermons(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_sermons_status ON sermons(status);
        CREATE INDEX IF NOT EXISTS idx_jobs_sermon ON processing_jobs(sermon_id);
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON processing_jobs(status);
      `);

      console.log('Database initialized:', this.dbPath);
    } catch (error) {
      console.error('Failed to initialize database:', error);
      throw error;
    }
  }

  /**
   * Create a new sermon entry
   * @param {object} sermonData - Sermon data
   * @returns {Promise<string>} Sermon ID
   */
  async createSermon(sermonData) {
    const id = uuidv4();
    const {
      title,
      language = null,
      audioPath = null,
      textPath = null,
      duration = null,
    } = sermonData;

    const stmt = this.db.prepare(`
      INSERT INTO sermons (id, title, language, audio_path, text_path, duration)
      VALUES (?, ?, ?, ?, ?, ?)
    `);

    stmt.run(id, title, language, audioPath, textPath, duration);

    return id;
  }

  /**
   * Get sermon by ID
   * @param {string} sermonId - Sermon ID
   * @returns {Promise<object>} Sermon data
   */
  async getSermon(sermonId) {
    const stmt = this.db.prepare('SELECT * FROM sermons WHERE id = ?');
    return stmt.get(sermonId);
  }

  /**
   * Get all sermons
   * @param {object} filters - Filter options
   * @returns {Promise<Array>} List of sermons
   */
  async getSermons(filters = {}) {
    let query = 'SELECT * FROM sermons';
    const conditions = [];
    const params = [];

    if (filters.status) {
      conditions.push('status = ?');
      params.push(filters.status);
    }

    if (filters.language) {
      conditions.push('language = ?');
      params.push(filters.language);
    }

    if (conditions.length > 0) {
      query += ' WHERE ' + conditions.join(' AND ');
    }

    query += ' ORDER BY created_at DESC';

    const stmt = this.db.prepare(query);
    return stmt.all(...params);
  }

  /**
   * Update sermon
   * @param {string} sermonId - Sermon ID
   * @param {object} updates - Fields to update
   * @returns {Promise<void>}
   */
  async updateSermon(sermonId, updates) {
    const fields = [];
    const values = [];

    for (const [key, value] of Object.entries(updates)) {
      const snakeKey = key.replace(/([A-Z])/g, '_$1').toLowerCase();
      fields.push(`${snakeKey} = ?`);
      values.push(value);
    }

    fields.push('updated_at = CURRENT_TIMESTAMP');
    values.push(sermonId);

    const query = `UPDATE sermons SET ${fields.join(', ')} WHERE id = ?`;
    const stmt = this.db.prepare(query);
    stmt.run(...values);
  }

  /**
   * Delete sermon
   * @param {string} sermonId - Sermon ID
   * @returns {Promise<void>}
   */
  async deleteSermon(sermonId) {
    // Get sermon to delete associated files
    const sermon = await this.getSermon(sermonId);

    if (sermon) {
      // Delete files
      const filesToDelete = [
        sermon.audio_path,
        sermon.text_path,
        sermon.sync_path,
      ].filter(Boolean);

      for (const filePath of filesToDelete) {
        try {
          await fs.unlink(filePath);
        } catch (error) {
          console.warn(`Failed to delete file: ${filePath}`, error);
        }
      }
    }

    // Delete from database
    const stmt = this.db.prepare('DELETE FROM sermons WHERE id = ?');
    stmt.run(sermonId);
  }

  /**
   * Save sync data to JSON file
   * @param {string} sermonId - Sermon ID
   * @param {object} syncData - Sync data
   * @returns {Promise<string>} Path to sync file
   */
  async saveSyncData(sermonId, syncData) {
    const filename = `${sermonId}.json`;
    const syncPath = path.join(config.paths.sync, filename);

    await fs.writeFile(syncPath, JSON.stringify(syncData, null, 2), 'utf-8');

    // Update sermon record
    await this.updateSermon(sermonId, { syncPath, status: 'completed' });

    return syncPath;
  }

  /**
   * Load sync data from file
   * @param {string} sermonId - Sermon ID
   * @returns {Promise<object>} Sync data
   */
  async loadSyncData(sermonId) {
    const sermon = await this.getSermon(sermonId);

    if (!sermon || !sermon.sync_path) {
      throw new Error('Sync data not found');
    }

    const data = await fs.readFile(sermon.sync_path, 'utf-8');
    return JSON.parse(data);
  }

  /**
   * Create processing job
   * @param {string} sermonId - Sermon ID
   * @param {string} type - Job type
   * @returns {Promise<string>} Job ID
   */
  async createJob(sermonId, type) {
    const id = uuidv4();

    const stmt = this.db.prepare(`
      INSERT INTO processing_jobs (id, sermon_id, type)
      VALUES (?, ?, ?)
    `);

    stmt.run(id, sermonId, type);

    return id;
  }

  /**
   * Update job status
   * @param {string} jobId - Job ID
   * @param {object} updates - Updates
   * @returns {Promise<void>}
   */
  async updateJob(jobId, updates) {
    const fields = [];
    const values = [];

    for (const [key, value] of Object.entries(updates)) {
      const snakeKey = key.replace(/([A-Z])/g, '_$1').toLowerCase();
      fields.push(`${snakeKey} = ?`);
      values.push(typeof value === 'object' ? JSON.stringify(value) : value);
    }

    if (updates.status === 'completed' || updates.status === 'failed') {
      fields.push('completed_at = CURRENT_TIMESTAMP');
    }

    values.push(jobId);

    const query = `UPDATE processing_jobs SET ${fields.join(', ')} WHERE id = ?`;
    const stmt = this.db.prepare(query);
    stmt.run(...values);
  }

  /**
   * Get job by ID
   * @param {string} jobId - Job ID
   * @returns {Promise<object>} Job data
   */
  async getJob(jobId) {
    const stmt = this.db.prepare('SELECT * FROM processing_jobs WHERE id = ?');
    const job = stmt.get(jobId);

    if (job && job.result) {
      job.result = JSON.parse(job.result);
    }

    return job;
  }

  /**
   * Save text file
   * @param {string} sermonId - Sermon ID
   * @param {string} text - Text content
   * @returns {Promise<string>} Path to text file
   */
  async saveTextFile(sermonId, text) {
    const filename = `${sermonId}.txt`;
    const textPath = path.join(config.paths.text, filename);

    await fs.writeFile(textPath, text, 'utf-8');

    return textPath;
  }

  /**
   * Load text file
   * @param {string} filePath - Path to text file
   * @returns {Promise<string>} Text content
   */
  async loadTextFile(filePath) {
    return await fs.readFile(filePath, 'utf-8');
  }

  /**
   * Close database connection
   */
  close() {
    if (this.db) {
      this.db.close();
    }
  }
}

export default new StorageService();
