// Quick test for sermon parsing
import { parseSermonData } from './src/utils/sermon.utils.js';
import fs from 'fs';

const data = JSON.parse(fs.readFileSync('../test/sermonRequest.json', 'utf-8'));
const parsed = parseSermonData(data);

console.log('Title:', parsed.title);
console.log('DateCode:', parsed.dateCode);
console.log('Sections count:', parsed.sections.length);
console.log('Total spans:', parsed.spans.length);
console.log('\nFirst 5 spans:');
parsed.spans.slice(0, 5).forEach((s, i) => {
  console.log(`${i + 1}. [${s.id}] ${s.textForMatching.substring(0, 70)}...`);
});
