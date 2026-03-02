import levenshtein from 'fast-levenshtein';

/**
 * Normalize text for comparison - handles contractions, accents, etc.
 * @param {string} str - String to normalize
 * @returns {string} Normalized string
 */
function normalizeForMatching(str) {
  if (!str) return '';
  return str
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '') // Remove accents
    .replace(/[''`]/g, ' ')          // Replace apostrophes with space (l'église -> l eglise)
    .replace(/[^\w\s]/g, '')         // Remove punctuation
    .replace(/\s+/g, ' ')            // Normalize whitespace
    .trim();
}

/**
 * Calculate similarity between two strings (0-1)
 * Handles language-specific variations like contractions
 * @param {string} str1 - First string
 * @param {string} str2 - Second string
 * @returns {number} Similarity score (0-1)
 */
export function calculateSimilarity(str1, str2) {
  // Normalize both strings for comparison
  const norm1 = normalizeForMatching(str1);
  const norm2 = normalizeForMatching(str2);
  
  if (norm1 === norm2) return 1.0;
  if (!norm1 || !norm2) return 0.0;
  
  const longer = norm1.length > norm2.length ? norm1 : norm2;
  const shorter = norm1.length > norm2.length ? norm2 : norm1;
  
  if (longer.length === 0) return 1.0;
  
  // Check if one contains the other (handles contractions)
  if (longer.includes(shorter) || shorter.includes(longer)) {
    return 0.85; // High score for partial matches
  }
  
  const distance = levenshtein.get(longer, shorter);
  return (longer.length - distance) / longer.length;
}

/**
 * Find best match for target in candidates
 * @param {string} target - String to match
 * @param {Array<string>} candidates - Array of candidate strings
 * @returns {{index: number, value: string, score: number}}
 */
export function findBestMatch(target, candidates) {
  let bestScore = 0;
  let bestIndex = -1;
  let bestValue = null;
  
  for (let i = 0; i < candidates.length; i++) {
    const score = calculateSimilarity(target, candidates[i]);
    if (score > bestScore) {
      bestScore = score;
      bestIndex = i;
      bestValue = candidates[i];
    }
  }
  
  return {
    index: bestIndex,
    value: bestValue,
    score: bestScore,
  };
}

/**
 * Find matching sequence in larger array using optimized search
 * Uses anchor-based matching for much faster alignment
 * @param {Array<string>} targetWords - Words to find
 * @param {Array<{word: string, start: number, end: number}>} transcribedWords - Words with timestamps
 * @param {number} startIndex - Where to start searching
 * @param {number} minConfidence - Minimum confidence threshold
 * @returns {{matches: Array, confidence: number, startIndex: number, endIndex: number}}
 */
export function findMatchingSequence(targetWords, transcribedWords, startIndex = 0, minConfidence = 0.7) {
  if (targetWords.length === 0 || transcribedWords.length === 0) {
    return { matches: [], confidence: 0, startIndex: -1, endIndex: -1 };
  }
  
  // OPTIMIZATION: Use anchor-based matching
  // Find strong anchor matches first, then expand around them
  const anchors = findAnchors(targetWords, transcribedWords, startIndex);
  
  if (anchors.length === 0) {
    // Fallback to limited window search if no anchors found
    return fallbackWindowSearch(targetWords, transcribedWords, startIndex, minConfidence);
  }
  
  let bestMatches = [];
  let bestConfidence = 0;
  let bestStartIndex = -1;
  let bestEndIndex = -1;
  
  // For each anchor, try to align around it
  for (const anchor of anchors) {
    // Estimate window based on anchor position
    const targetRatio = anchor.targetIndex / targetWords.length;
    const estimatedStart = Math.max(startIndex, anchor.sourceIndex - Math.floor(anchor.targetIndex * 1.5));
    const estimatedEnd = Math.min(
      transcribedWords.length,
      anchor.sourceIndex + Math.floor((targetWords.length - anchor.targetIndex) * 1.5)
    );
    
    const window = transcribedWords.slice(estimatedStart, estimatedEnd);
    const alignment = alignSequencesOptimized(targetWords, window);
    
    if (alignment.confidence > bestConfidence) {
      bestConfidence = alignment.confidence;
      bestMatches = alignment.matches;
      bestStartIndex = estimatedStart;
      bestEndIndex = estimatedEnd - 1;
    }
    
    // Early exit on excellent match
    if (alignment.confidence >= 0.9) {
      break;
    }
  }
  
  return {
    matches: bestMatches,
    confidence: bestConfidence,
    startIndex: bestStartIndex,
    endIndex: bestEndIndex,
  };
}

/**
 * Find anchor words (distinctive words that match well)
 * @param {Array<string>} targetWords 
 * @param {Array} transcribedWords 
 * @param {number} startIndex 
 * @returns {Array<{targetIndex: number, sourceIndex: number, similarity: number}>}
 */
function findAnchors(targetWords, transcribedWords, startIndex) {
  const anchors = [];
  
  // Sample distinctive words from target (longer words are more distinctive)
  const sampleIndices = [];
  
  // Take samples at 25%, 50%, 75% of the paragraph
  const samplePositions = [0.25, 0.5, 0.75];
  for (const pos of samplePositions) {
    const idx = Math.floor(targetWords.length * pos);
    if (targetWords[idx] && targetWords[idx].length >= 4) {
      sampleIndices.push(idx);
    }
  }
  
  // Also add long distinctive words (6+ chars)
  for (let i = 0; i < targetWords.length; i++) {
    if (targetWords[i].length >= 6 && !sampleIndices.includes(i)) {
      sampleIndices.push(i);
      if (sampleIndices.length >= 8) break; // Limit anchors
    }
  }
  
  // Find matches for sample words
  for (const targetIdx of sampleIndices) {
    const targetWord = targetWords[targetIdx];
    
    // Search in a reasonable range
    const searchEnd = Math.min(transcribedWords.length, startIndex + targetWords.length * 3);
    
    for (let j = startIndex; j < searchEnd; j++) {
      const similarity = calculateSimilarity(targetWord, transcribedWords[j].word);
      if (similarity >= 0.8) {
        anchors.push({
          targetIndex: targetIdx,
          sourceIndex: j,
          similarity,
        });
        break; // Found good match for this anchor
      }
    }
  }
  
  return anchors;
}

/**
 * Fallback window search with limited iterations
 */
function fallbackWindowSearch(targetWords, transcribedWords, startIndex, minConfidence) {
  let bestMatches = [];
  let bestConfidence = 0;
  let bestStartIndex = -1;
  let bestEndIndex = -1;
  
  const windowSize = Math.floor(targetWords.length * 1.5);
  const maxIterations = 20; // Limit search iterations
  const step = Math.max(1, Math.floor((transcribedWords.length - startIndex) / maxIterations));
  
  for (let i = startIndex; i < transcribedWords.length && i < startIndex + windowSize * 3; i += step) {
    const endIdx = Math.min(transcribedWords.length, i + windowSize);
    const window = transcribedWords.slice(i, endIdx);
    const alignment = alignSequencesOptimized(targetWords, window);
    
    if (alignment.confidence > bestConfidence) {
      bestConfidence = alignment.confidence;
      bestMatches = alignment.matches;
      bestStartIndex = i;
      bestEndIndex = endIdx - 1;
    }
    
    if (alignment.confidence >= 0.85) break;
  }
  
  return {
    matches: bestMatches,
    confidence: bestConfidence,
    startIndex: bestStartIndex,
    endIndex: bestEndIndex,
  };
}

/**
 * Optimized sequence alignment - O(n*m) instead of O(n*m*k)
 * Uses greedy matching with local adjustments
 * @param {Array<string>} target - Target words
 * @param {Array<{word: string, start: number, end: number}>} source - Source words with timestamps
 * @returns {{matches: Array, confidence: number}}
 */
function alignSequencesOptimized(target, source) {
  const m = target.length;
  const n = source.length;
  
  if (m === 0 || n === 0) {
    return { matches: [], confidence: 0 };
  }
  
  const matches = [];
  let targetIdx = 0;
  let sourceIdx = 0;
  
  while (targetIdx < m && sourceIdx < n) {
    const targetWord = target[targetIdx];
    
    // Look ahead up to 3 positions for best match
    let bestMatch = { similarity: 0, offset: 0 };
    const lookAhead = Math.min(3, n - sourceIdx);
    
    for (let offset = 0; offset < lookAhead; offset++) {
      const similarity = calculateSimilarity(targetWord, source[sourceIdx + offset].word);
      if (similarity > bestMatch.similarity) {
        bestMatch = { similarity, offset };
      }
    }
    
    if (bestMatch.similarity >= 0.5) {
      sourceIdx += bestMatch.offset;
      matches.push({
        targetWord,
        sourceWord: source[sourceIdx].word,
        start: source[sourceIdx].start,
        end: source[sourceIdx].end,
        similarity: bestMatch.similarity,
      });
      sourceIdx++;
    }
    
    targetIdx++;
  }
  
  // Calculate confidence
  const coverage = matches.length / m;
  const avgSimilarity = matches.length > 0 
    ? matches.reduce((sum, m) => sum + m.similarity, 0) / matches.length 
    : 0;
  
  const confidence = (coverage * 0.6) + (avgSimilarity * 0.4);
  
  return {
    matches,
    confidence: Math.min(1.0, Math.max(0.0, confidence)),
  };
}

/**
 * Align two sequences - exported for backward compatibility
 * Now uses optimized algorithm
 * @param {Array<string>} target - Target words
 * @param {Array<{word: string, start: number, end: number}>} source - Source words with timestamps
 * @returns {{matches: Array, confidence: number}}
 */
export function alignSequences(target, source) {
  return alignSequencesOptimized(target, source);
}

/**
 * Calculate match quality metrics
 * @param {Array} matches - Array of matches from alignment
 * @returns {{avgSimilarity: number, coverage: number, gaps: number}}
 */
export function calculateMatchQuality(matches) {
  if (matches.length === 0) {
    return { avgSimilarity: 0, coverage: 0, gaps: 0 };
  }
  
  const avgSimilarity = matches.reduce((sum, m) => sum + (m.similarity || 0), 0) / matches.length;
  
  // Calculate coverage (how many target words matched)
  const coverage = matches.filter(m => m.similarity >= 0.7).length / matches.length;
  
  // Calculate gaps (time jumps between consecutive matches)
  let gaps = 0;
  for (let i = 1; i < matches.length; i++) {
    const timeDiff = matches[i].start - matches[i - 1].end;
    if (timeDiff > 2.0) { // More than 2 seconds gap
      gaps++;
    }
  }
  
  return {
    avgSimilarity,
    coverage,
    gaps,
  };
}
