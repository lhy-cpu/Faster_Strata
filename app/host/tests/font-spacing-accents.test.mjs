import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const css = await readFile(new URL('../src/styles/kit/tokens.css', import.meta.url), 'utf8');

test('the UI uses the native font stack for text and spacing accents', () => {
  assert.match(css, /--st-font:\s*system-ui\s*,[^;]+,\s*sans-serif\s*;/);
  assert.doesNotMatch(css, /@font-face/);
});
