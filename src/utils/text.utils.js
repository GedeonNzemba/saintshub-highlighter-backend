/**
 * Text normalization and preprocessing utilities
 */

/**
 * Normalize text for alignment
 * @param {string} text - Input text
 * @returns {string} Normalized text
 */
export function normalizeText(text) {
  if (!text) return '';
  
  return text
    .toLowerCase()
    .normalize('NFD') // Decompose accented characters
    .replace(/[\u0300-\u036f]/g, '') // Remove diacritics
    .replace(/[^\w\s]/g, ' ') // Remove punctuation
    .replace(/\s+/g, ' ') // Normalize whitespace
    .trim();
}

/**
 * Split text into paragraphs
 * @param {string} text - Input text
 * @returns {Array<{index: number, text: string, normalized: string}>}
 */
export function splitIntoParagraphs(text) {
  if (!text) return [];
  
  const paragraphs = text
    .split(/\n\s*\n/) // Split by double newlines
    .map(p => p.trim())
    .filter(p => p.length > 0);
  
  return paragraphs.map((text, index) => ({
    index,
    text,
    normalized: normalizeText(text),
  }));
}

/**
 * Tokenize text into words
 * @param {string} text - Input text
 * @returns {Array<string>}
 */
export function tokenize(text) {
  return text
    .split(/\s+/)
    .filter(word => word.length > 0);
}

/**
 * Remove extra whitespace from text
 * @param {string} text - Input text
 * @returns {string}
 */
export function cleanWhitespace(text) {
  return text.replace(/\s+/g, ' ').trim();
}

/**
 * Extract numbers from text
 * @param {string} text - Input text
 * @returns {string} Text with numbers removed
 */
export function removeNumbers(text) {
  return text.replace(/\d+/g, '');
}

/**
 * Calculate word count
 * @param {string} text - Input text
 * @returns {number}
 */
export function wordCount(text) {
  return tokenize(normalizeText(text)).length;
}

/**
 * Check if two texts are similar (for debugging)
 * @param {string} text1 - First text
 * @param {string} text2 - Second text
 * @returns {boolean}
 */
export function areSimilar(text1, text2, threshold = 0.8) {
  const norm1 = normalizeText(text1);
  const norm2 = normalizeText(text2);
  
  if (norm1 === norm2) return true;
  
  const words1 = tokenize(norm1);
  const words2 = tokenize(norm2);
  
  const commonWords = words1.filter(w => words2.includes(w)).length;
  const similarity = (2 * commonWords) / (words1.length + words2.length);
  
  return similarity >= threshold;
}

/**
 * Extract sentences from paragraph
 * @param {string} paragraph - Input paragraph
 * @returns {Array<string>}
 */
export function splitIntoSentences(paragraph) {
  // Simple sentence splitting - can be improved
  return paragraph
    .split(/[.!?]+/)
    .map(s => s.trim())
    .filter(s => s.length > 0);
}
