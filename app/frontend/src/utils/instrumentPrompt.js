// What a Performance channel sends to the model for the instrument picked on it.
//
// Stable Audio 3 follows its training tags: "TrackType: Instrument" asks for one
// isolated part instead of a full track (Stability's prompt guide). A key pulls
// drums towards melodic music, so only the pitched instruments get it (measured
// 22 Dec 2026). "Free" sends the text without tags, which is also what LoRAs trained
// on someone's own captions want. In Bars mode it gets the tempo too: without one the
// model mostly plays a tempo of its own.

export const FREE = 'free';

export const INSTRUMENTS = [
    { id: FREE, label: 'Free' },
    { id: 'drums', label: 'Drums', tag: 'Drums' },
    { id: 'bass', label: 'Bass', tag: 'Bass', pitched: true },
    { id: 'synth', label: 'Synth', tag: 'Synth', pitched: true },
    { id: 'pad', label: 'Pad', tag: 'Synth Pad', pitched: true },
    { id: 'piano', label: 'Piano', tag: 'Piano', pitched: true },
    { id: 'guitar', label: 'Guitar', tag: 'Guitar', pitched: true },
];

const HAS_BPM = /\b\d{2,3}(\.\d+)?\s*bpm\b|\bbpm\s*[:=]?\s*\d{2,3}\b/i;
// A lower-case "a minor" counts only where the phrase ends: "a minor detail" isn't a key.
const MODE = String.raw`\s?(#|b|♯|♭|[ -]?sharp|[ -]?flat)?\s*(major|minor|maj|min)\b`;
const HAS_KEY = new RegExp(`(^|[^A-Za-z])([A-Gb-g]${MODE}|a${MODE}\\s*([,.;]|$))`);

export function buildPrompt({ text, instrument, bpm, key, barsMode }) {
    const typed = (text || '').trim();
    const picked = INSTRUMENTS.find((i) => i.id === instrument);
    const tempo = bpm && !HAS_BPM.test(typed) ? [`${Math.round(bpm)} BPM`] : [];
    const words = typed.replace(/[\s,]+$/, '');
    if (!typed) return typed;
    if (!picked?.tag || /\btracktype\s*:/i.test(typed)) {
        return barsMode && tempo.length ? [words, ...tempo].join(', ') : typed;
    }

    const parts = [`TrackType: Instrument, Instruments: ${picked.tag}`, words];
    const wantedKey = (key || '').trim();
    if (picked.pitched && wantedKey && !HAS_KEY.test(typed)
        && !typed.toLowerCase().includes(wantedKey.toLowerCase())) {
        parts.push(wantedKey);
    }
    return [...parts, ...tempo].join(', ');
}
