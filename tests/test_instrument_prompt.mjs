// The prompt a Performance channel sends for the instrument picked on it.
//
// Run:  node tests/test_instrument_prompt.mjs
import assert from 'node:assert';
import { buildPrompt, INSTRUMENTS } from '../app/frontend/src/utils/instrumentPrompt.js';

const p = (text, instrument, key = 'E minor', bpm = 122) => buildPrompt({ text, instrument, key, bpm });
const bars = (text, instrument = 'free', bpm = 122) => buildPrompt({ text, instrument, key: 'E minor', bpm, barsMode: true });

assert.equal(p('dark techno', 'drums'), 'TrackType: Instrument, Instruments: Drums, dark techno, 122 BPM', 'drums never get the key');
assert.equal(p('noisy riff', 'bass'), 'TrackType: Instrument, Instruments: Bass, noisy riff, E minor, 122 BPM');
assert.equal(p('noisy riff', 'bass', ''), 'TrackType: Instrument, Instruments: Bass, noisy riff, 122 BPM');
assert.equal(p('tehran street, 90 bpm', 'free'), 'tehran street, 90 bpm', 'Free is untouched');
assert.equal(p('x', undefined), 'x', 'older sessions have no instrument');
assert.equal(p('x', 'theremin'), 'x', 'an unknown instrument sends the text');
assert.equal(p('riff, 90 bpm', 'bass'), 'TrackType: Instrument, Instruments: Bass, riff, 90 bpm, E minor', 'a typed tempo wins');
for (const typed of ['riff in D minor', 'riff, F# maj', 'riff, Bb minor', 'riff, e minor', 'riff 120 d minor', 'pad, a minor, slow', 'riff in f# minor']) {
    assert.equal(p(typed, 'synth'), `TrackType: Instrument, Instruments: Synth, ${typed}, 122 BPM`, `a typed key wins: ${typed}`);
}
assert.equal(p('a minor detail', 'pad'), 'TrackType: Instrument, Instruments: Synth Pad, a minor detail, E minor, 122 BPM');
assert.equal(p('TrackType: Music, funk', 'drums'), 'TrackType: Music, funk', 'typed tags win');
assert.equal(p('riff, ', 'bass', '', 121.6), 'TrackType: Instrument, Instruments: Bass, riff, 122 BPM');
assert.equal(p('  ', 'drums'), '', 'no text, no prompt');
assert.equal(p('dark techno', 'free'), 'dark techno', 'Free adds nothing in Sec mode');
assert.equal(bars('dark techno, '), 'dark techno, 122 BPM', 'Free gets the tempo in Bars mode, never the key');
assert.equal(bars('dark techno', undefined, 121.6), 'dark techno, 122 BPM');
assert.equal(bars('  '), '', 'no text, no prompt');
for (const typed of ['techno 90 bpm', 'techno, 90.5 BPM', 'Genre: Techno, BPM: 128', 'techno, bpm 128']) {
    assert.equal(bars(typed), typed, `a typed tempo wins: ${typed}`);
}
assert.equal(bars('riff, BPM: 128', 'bass'), 'TrackType: Instrument, Instruments: Bass, riff, BPM: 128, E minor');
assert.equal(bars('TrackType: Music, funk', 'drums'), 'TrackType: Music, funk, 122 BPM', 'typed tags still get the tempo');
assert.equal(INSTRUMENTS[0].id, 'free');
console.log('all passed');
