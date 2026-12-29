import React, { useEffect, useRef, useState } from 'react';
import { Box, Button, Typography, ToggleButton, Slider, useTheme } from '@mui/material';
import { Radio as LiveIcon, Play as PlayIcon, Square as StopIcon, SkipForward as NextIcon } from 'lucide-react';
import Tooltip from '../Tooltip';
import api from '../../api';
import { TIPS } from '../../tooltips';
import RotaryKnob from '../RotaryKnob';
import { MidiMappable } from '../MidiContext';
import { PerformanceEngine } from '../../utils/performanceAudio';
import { faderPosToDb, faderDbToPos, FADER_MAX_DB } from '../../utils/faderLaw';
import { performanceChannelStyles as chStyles } from '../../theme';

/**
 * Playback — hear a bend change while it is being changed.
 *
 * Play loops one clip (this seed, prompt and length). Every change to the
 * bend re-renders that same clip and the player crossfades to the new render
 * at the same position, about one render later: the material stays put, so
 * what is heard changing is the bend. Next moves on to the following
 * stretch of the music, which then loops.
 *
 * It runs on the backend's chunk chain (app/core/bending/live.py): the clip
 * is cut from the middle of a longer render, never from a clip's wound-down
 * end, and what Next continues from is always a clean render, so a bend
 * never feeds back into itself.
 *
 * Playback goes through one Performance channel strip (a one-channel
 * PerformanceEngine: the same filter, gain, delay and reverb sends, master
 * limiter and output routing as the Performance page), so the live sound
 * can be played like a channel there. One buffer source at a time on a
 * shared timeline: a re-render of the clip being played swaps in with an
 * equal-gain crossfade; a new clip (Next) is scheduled at the loop boundary.
 *
 * params: {model_id, prompt, steps, seed, loras, bend_patch} — sent on
 *   start and, debounced, whenever it changes.
 */
const XFADE = 0.08;          // s, swap crossfade
const EDGE = 0.003;          // s, fade at a chunk's edges so a loop wrap never clicks
const STORE_KEY = 'fragmenta.bend.live.v1';

// Same knobs, ranges and tapers as a Performance channel (PerformanceChannel.js).
const GAIN_DB_MIN = -60;
const gainDbToLinear = (db) => (db <= GAIN_DB_MIN ? 0 : Math.pow(10, db / 20));
const bipolarToFilterFreqs = (pos) => ({
    lpf: pos <= 0 ? 20 * Math.pow(1000, 1 + pos) : 20000,
    hpf: pos >= 0 ? 20 * Math.pow(1000, pos) : 20,
});
const fmtHz = (hz) => (hz < 1000 ? `${Math.round(hz)}` : `${(hz / 1000).toFixed(hz < 10000 ? 1 : 0)}k`);
const fmtFilter = (pos) => {
    if (Math.abs(pos) < 0.005) return 'Off';
    const { lpf, hpf } = bipolarToFilterFreqs(pos);
    return pos < 0 ? `LP ${fmtHz(lpf)}` : `HP ${fmtHz(hpf)}`;
};
const fmtPercent = (v) => `${Math.round(v * 100)}%`;
const KNOB_DEFS = [
    { key: 'gain', label: 'Gain', min: GAIN_DB_MIN, max: FADER_MAX_DB, default: 0, scale: 'fader' },
    { key: 'filter', label: 'Filter', min: -1, max: 1, default: 0, scale: 'bipolar' },
    { key: 'delay', label: 'Delay', min: 0, max: 1, default: 0 },
    { key: 'reverb', label: 'Reverb', min: 0, max: 1, default: 0 },
];
const DEFAULT_KNOBS = Object.fromEntries(KNOB_DEFS.map(k => [k.key, k.default]));

const readStore = () => {
    try { return JSON.parse(window.localStorage.getItem(STORE_KEY) || '{}') || {}; } catch { return {}; }
};
const writeStore = (patch) => {
    try { window.localStorage.setItem(STORE_KEY, JSON.stringify({ ...readStore(), ...patch })); } catch { /* fine */ }
};

const fadeEdges = (buffer) => {
    const n = Math.floor(buffer.sampleRate * EDGE);
    for (let c = 0; c < buffer.numberOfChannels; c++) {
        const d = buffer.getChannelData(c);
        for (let i = 0; i < n && i < d.length; i++) {
            const g = i / n;
            d[i] *= g;
            d[d.length - 1 - i] *= g;
        }
    }
    return buffer;
};

export default function BendLive({
    on, onChange, params, length, onLengthChange, disabled = false, onNotice, onLoading, accent,
}) {
    const theme = useTheme();
    const stored = useRef(readStore()).current;
    const [knobs, setKnobs] = useState({ ...DEFAULT_KNOBS, ...(stored.knobs || {}) });
    const [status, setStatus] = useState({ renderMs: null, count: 0, error: null });
    const engineRef = useRef(null);      // PerformanceEngine(1); channels[0] is ours
    // A change has been sent and the clip that carries it isn't here yet.
    const [waiting, setWaiting] = useState(false);
    const askedRef = useRef(0);          // version the backend gave the last change
    const heardRef = useRef(0);          // version of the last clip received
    const curRef = useRef(null);         // { src, gain, startAt, duration, chunk }
    const runRef = useRef(0);            // bumps on every start/stop; stale loops exit
    const seqRef = useRef(0);
    const meterRef = useRef(null);
    const meterRafRef = useRef(null);
    // The length travels with the rest: a new one is new material, like a seed.
    const body = { ...(params || {}), loop: true, chunk_sec: length };
    const paramsKey = JSON.stringify(body);
    const paramsRef = useRef(body);
    paramsRef.current = body;
    const onRef = useRef(on);
    onRef.current = on;
    const knobsRef = useRef(knobs);
    knobsRef.current = knobs;

    const applyKnob = (strip, key, value) => {
        if (key === 'gain') strip.setUserGain(gainDbToLinear(value));
        else if (key === 'filter') {
            const { lpf, hpf } = bipolarToFilterFreqs(value);
            strip.setFilter(lpf);
            strip.setHighpass(hpf);
        } else if (key === 'delay') strip.setDelayMix(value);
        else if (key === 'reverb') strip.setReverbMix(value);
    };

    // The engine (and with it the AudioContext) exists only once Live has
    // been switched on; the strip gets the remembered knobs right away.
    const engine = () => {
        if (!engineRef.current) {
            engineRef.current = new PerformanceEngine(1);
            const strip = engineRef.current.channels[0];
            Object.entries(knobsRef.current).forEach(([k, v]) => applyKnob(strip, k, v));
        }
        const c = engineRef.current.ctx;
        if (c.state === 'suspended') c.resume().catch(() => {});
        return engineRef.current;
    };
    const ctx = () => engine().ctx;
    const strip = () => engine().channels[0];

    const stopAudio = () => {
        const cur = curRef.current;
        if (cur) {
            try { cur.gain.gain.cancelScheduledValues(0); cur.gain.gain.value = 0; cur.src.stop(); } catch { /* done */ }
            curRef.current = null;
        }
    };

    // Every request that changes the sound answers with a version number.
    const send = (route, body) => {
        const run = runRef.current;
        return api.post(`/api/bend/live/${route}`, body).then(({ data }) => {
            if (runRef.current !== run) return;
            askedRef.current = Math.max(askedRef.current, Number(data?.version) || 0);
            setWaiting(askedRef.current > heardRef.current);
        });
    };

    // When the clip being played ends its current pass: the end of the
    // first pass for one not started yet, otherwise the next multiple of its
    // length.
    const boundaryOf = (cur, now) => {
        if (!cur) return now + 0.05;
        if (now < cur.startAt) return cur.startAt + cur.duration;
        return cur.startAt + Math.ceil((now - cur.startAt + 1e-4) / cur.duration) * cur.duration;
    };

    const makeSource = (buffer, at, gainAt) => {
        const c = ctx();
        const gain = c.createGain();
        gain.gain.setValueAtTime(gainAt, at);
        gain.connect(strip().hpf);     // into the channel strip's filter → gain → sends → master
        const src = c.createBufferSource();
        src.buffer = buffer;
        src.loop = true;
        src.connect(gain);
        return { src, gain };
    };

    // A re-render of the clip being played: swap at the same position. One
    // that is only scheduled (Next, not started yet) is replaced at its start
    // time: starting it now would cut the clip still playing.
    const swap = (buffer, chunk) => {
        const c = ctx();
        const now = c.currentTime;
        const prev = curRef.current;
        if (prev && now < prev.startAt) {
            const at = prev.startAt;
            const next = makeSource(buffer, at, 1);
            next.src.start(at);
            try { prev.src.stop(); } catch { /* done */ }
            try { prev.gain.disconnect(); } catch { /* done */ }
            curRef.current = { ...next, startAt: at, duration: buffer.duration, chunk };
            return;
        }
        const offset = prev ? (now - prev.startAt) % prev.duration : 0;
        const { src, gain } = makeSource(buffer, now, prev ? 0 : 1);
        if (prev) gain.gain.linearRampToValueAtTime(1, now + XFADE);
        src.start(now, offset);
        if (prev) {
            prev.gain.gain.setValueAtTime(1, now);
            prev.gain.gain.linearRampToValueAtTime(0, now + XFADE);
            try { prev.src.stop(now + XFADE + 0.01); } catch { /* done */ }
        }
        curRef.current = { src, gain, startAt: now - offset, duration: buffer.duration, chunk };
    };

    // Another clip (Next, a new seed, a new length): after the current pass.
    const append = (buffer, chunk) => {
        const c = ctx();
        const now = c.currentTime;
        const prev = curRef.current;
        const at = Math.max(boundaryOf(prev, now), now + 0.05);
        const { src, gain } = makeSource(buffer, at, 1);
        src.start(at);
        if (prev) {
            try { prev.src.stop(at); } catch { /* done */ }
        }
        curRef.current = { src, gain, startAt: at, duration: buffer.duration, chunk };
    };

    // The pull loop: one long-poll after another while playing. The answer
    // comes when a change has been rendered.
    const pull = async (run) => {
        while (runRef.current === run && onRef.current) {
            let resp;
            try {
                resp = await fetch(`/api/bend/live/next?after=${seqRef.current}&timeout=25`, { cache: 'no-store' });
            } catch {
                await new Promise(r => setTimeout(r, 500));
                continue;
            }
            if (runRef.current !== run) return;
            if (resp.status === 204) continue;
            if (!resp.ok) {
                let msg = `Live render failed (HTTP ${resp.status}).`;
                try { msg = (await resp.json())?.error || msg; } catch { /* keep */ }
                setStatus(st => ({ ...st, error: msg }));
                onNotice?.('error', msg);
                onChange?.(false);
                return;
            }
            const seq = parseInt(resp.headers.get('x-live-seq') || '0', 10);
            const version = parseInt(resp.headers.get('x-live-version') || '0', 10);
            const renderMs = parseInt(resp.headers.get('x-live-render-ms') || '0', 10);
            const chunk = resp.headers.get('x-live-chunk');
            try {
                const w = JSON.parse(resp.headers.get('x-live-warnings') || '[]');
                if (Array.isArray(w) && w.length) onNotice?.('warning', w);
            } catch { /* none */ }
            let buffer;
            try {
                buffer = fadeEdges(await ctx().decodeAudioData(await resp.arrayBuffer()));
            } catch {
                continue;
            }
            if (runRef.current !== run) return;
            seqRef.current = Math.max(seqRef.current, seq);
            heardRef.current = Math.max(heardRef.current, version);
            if (curRef.current && curRef.current.chunk === chunk) swap(buffer, chunk);
            else append(buffer, chunk);
            setWaiting(askedRef.current > heardRef.current);
            setStatus(st => ({ ...st, renderMs, count: st.count + 1 }));
        }
    };

    const firstKeyRef = useRef(paramsKey);

    // While the first clip renders, say so when it is the model's weights
    // that are being loaded (~20 s the first time, a blink after that).
    const first = on && status.count === 0 && !status.error;
    useEffect(() => {
        if (!first) return undefined;
        const t0 = Date.now();
        const t = setInterval(() => {
            api.get('/api/generation-progress')
                .then(({ data }) => onLoading?.(data?.phase === 'loading' && Date.now() - t0 > 700))
                .catch(() => {});
        }, 300);
        return () => { clearInterval(t); onLoading?.(false); };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [first]);

    // Switch on / off.
    useEffect(() => {
        if (!on) {
            runRef.current += 1;
            stopAudio();
            api.post('/api/bend/live/stop', {}).catch(() => {});
            setWaiting(false);
            return undefined;
        }
        const run = ++runRef.current;
        seqRef.current = 0;
        stopAudio();
        setStatus({ renderMs: null, count: 0, error: null });
        askedRef.current = heardRef.current = 0;
        setWaiting(true);
        ctx();
        // The start carries the board as it is: nothing is left to send.
        firstKeyRef.current = paramsKey;
        send('start', paramsRef.current)
            .then(() => { if (runRef.current === run) pull(run); })
            .catch((err) => {
                const msg = err?.response?.data?.error || 'Live could not start.';
                onNotice?.('error', typeof msg === 'string' ? msg : 'Live could not start.');
                onChange?.(false);
            });
        return () => { if (runRef.current === run) runRef.current += 1; };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [on]);

    // Level meter, as on a Performance channel, while Live is on.
    useEffect(() => {
        if (!on) {
            if (meterRef.current) meterRef.current.style.clipPath = 'inset(0 100% 0 0)';
            return undefined;
        }
        const data = new Uint8Array(128);
        const tick = () => {
            const el = meterRef.current;
            const e = engineRef.current;
            if (el && e) {
                const an = e.channels[0].analyser;
                an.getByteTimeDomainData(data);
                let peak = 0;
                for (let i = 0; i < data.length; i++) {
                    const v = Math.abs(data[i] - 128) / 128;
                    if (v > peak) peak = v;
                }
                el.style.clipPath = `inset(0 ${Math.max(0, 100 - peak * 100).toFixed(1)}% 0 0)`;
            }
            meterRafRef.current = requestAnimationFrame(tick);
        };
        meterRafRef.current = requestAnimationFrame(tick);
        return () => cancelAnimationFrame(meterRafRef.current);
    }, [on]);

    // Params / patch changed while live: debounced, latest wins.
    useEffect(() => {
        if (!on) { firstKeyRef.current = paramsKey; return undefined; }
        if (firstKeyRef.current === paramsKey) return undefined;
        const t = setTimeout(() => {
            firstKeyRef.current = paramsKey;
            send('set', paramsRef.current).catch(() => {});
        }, 150);
        return () => clearTimeout(t);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [paramsKey, on]);

    const handleKnob = (key, value) => {
        setKnobs(prev => {
            const next = { ...prev, [key]: value };
            writeStore({ knobs: next });
            return next;
        });
        if (engineRef.current) applyKnob(engineRef.current.channels[0], key, value);
    };

    useEffect(() => () => {
        runRef.current += 1;
        stopAudio();
        if (onRef.current) api.post('/api/bend/live/stop', {}).catch(() => {});
        try { engineRef.current?.dispose(); } catch { /* fine */ }
        engineRef.current = null;
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const line = status.error || (!on ? ''
        : status.count === 0 ? 'Rendering…'
            : `Playing · last change took ${status.renderMs} ms`);

    const deep = theme.palette.bend?.dark || accent;

    return (
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <Tooltip title={TIPS.bend.livePlay}>
                    <span>
                        <ToggleButton
                            size="small" value="play" color="bend" selected={on} disabled={disabled}
                            onChange={() => onChange?.(!on)}
                            sx={{ px: 1.5, gap: 0.5 }}
                        >
                            {on ? <StopIcon size={14} /> : <PlayIcon size={14} />} {on ? 'Stop' : 'Play'}
                        </ToggleButton>
                    </span>
                </Tooltip>
                <Tooltip title={TIPS.bend.liveNext}>
                    <span>
                        <Button size="small" variant="text" startIcon={<NextIcon size={14} />}
                                disabled={disabled || !on || waiting}
                                onClick={() => { setWaiting(true); send('advance', {}).catch(() => setWaiting(false)); }}>
                            Next
                        </Button>
                    </span>
                </Tooltip>
                {on && <LiveIcon size={16} style={{ color: accent, opacity: waiting ? 0.35 : 1 }} />}
            </Box>
            <Tooltip title={TIPS.bend.liveLength}>
                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5 }}>
                    <Typography variant="caption" color="textSecondary">length</Typography>
                    <Slider size="small" value={length} min={1} max={12} step={0.5} disabled={disabled}
                            onChange={(_, v) => onLengthChange?.(v)}
                            sx={{ width: 110 }} />
                    <Typography variant="caption">{length}s</Typography>
                </Box>
            </Tooltip>

            {/* The channel: the Performance strip's knobs and meter, so the
                live sound is played, not just heard. */}
            <Box sx={chStyles.knobsGrid}>
                {KNOB_DEFS.map((k) => {
                    const isFader = k.scale === 'fader';
                    const isBipolar = k.scale === 'bipolar';
                    const knobProps = isFader
                        ? {
                            value: faderDbToPos(knobs[k.key]),
                            min: 0, max: 1, step: 0.005, detent: 0,
                            center: faderDbToPos(k.default), origin: 0,
                            format: (pos) => {
                                const db = faderPosToDb(pos);
                                return db <= GAIN_DB_MIN + 0.05 ? '−∞' : `${db > 0 ? '+' : ''}${db.toFixed(1)} dB`;
                            },
                            onChange: (pos) => handleKnob(k.key, faderPosToDb(pos)),
                        }
                        : {
                            value: knobs[k.key],
                            min: k.min, max: k.max, step: 0.01,
                            center: k.default, detent: isBipolar ? 0.06 : 0,
                            format: isBipolar ? fmtFilter : fmtPercent,
                            onChange: (v) => handleKnob(k.key, v),
                        };
                    return (
                        <MidiMappable
                            key={k.key}
                            id={`bend.live.${k.key}`}
                            label={`Live · ${k.label}`}
                            kind="continuous"
                            curve={isFader ? 'fader' : 'linear'}
                            min={k.min}
                            max={k.max}
                            value={knobs[k.key]}
                            onChange={(v) => handleKnob(k.key, v)}
                            sx={{ alignItems: 'center' }}
                        >
                            <RotaryKnob
                                {...knobProps}
                                size={46}
                                color={deep}
                                label={k.label}
                                ariaLabel={`${k.label} · Live`}
                            />
                        </MidiMappable>
                    );
                })}
            </Box>
            <Box sx={chStyles.meterTrack}>
                <Box ref={meterRef} sx={chStyles.meterFill(accent, deep)} />
            </Box>

            {line && (
                <Typography variant="caption"
                            sx={{ color: status.error ? 'error.main' : (waiting ? 'text.disabled' : 'text.secondary') }}>
                    {line}
                </Typography>
            )}
        </Box>
    );
}
