import multer from 'multer';
import path from 'path';
import { v4 as uuidv4 } from 'uuid';
import config from '../../config/index.js';

// Configure storage
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    cb(null, config.paths.upload);
  },
  filename: (req, file, cb) => {
    const uniqueName = `${uuidv4()}${path.extname(file.originalname)}`;
    cb(null, uniqueName);
  },
});

// File filter
const fileFilter = (req, file, cb) => {
  // Audio file types
  const audioMimeTypes = [
    'audio/mpeg',
    'audio/mp3',
    'audio/wav',
    'audio/wave',
    'audio/x-wav',
    'audio/mp4',
    'audio/m4a',
    'audio/x-m4a',
    'audio/aac',
    'audio/ogg',
    'audio/webm',
    'audio/flac',
  ];

  // Text file types
  const textMimeTypes = [
    'text/plain',
    'application/octet-stream', // For .txt files sometimes
  ];

  const allowedMimeTypes = [...audioMimeTypes, ...textMimeTypes];

  if (allowedMimeTypes.includes(file.mimetype) || file.originalname.endsWith('.txt')) {
    cb(null, true);
  } else {
    cb(new Error(`Invalid file type: ${file.mimetype}. Allowed: audio and text files.`), false);
  }
};

// Create multer upload middleware
export const upload = multer({
  storage,
  fileFilter,
  limits: {
    fileSize: config.limits.maxFileSize,
  },
});

// Handle multer errors
export const handleUploadError = (err, req, res, next) => {
  console.log('=== handleUploadError called ===');
  console.log('Error:', err);
  
  if (err instanceof multer.MulterError) {
    console.log('Multer error:', err.code, err.message);
    if (err.code === 'LIMIT_FILE_SIZE') {
      return res.status(400).json({
        success: false,
        error: `File too large. Maximum size: ${config.limits.maxFileSize / 1000000}MB`,
      });
    }
    return res.status(400).json({
      success: false,
      error: `Upload error: ${err.message}`,
    });
  }

  if (err) {
    console.log('Other error:', err.message);
    return res.status(400).json({
      success: false,
      error: err.message,
    });
  }

  next();
};
