import React, { useEffect, useRef, useState } from 'react';
import { Box, Typography, IconButton, List, ListItem } from '@mui/material';
import {
    Play as PlayIcon, Square as StopIcon, Info as InfoIcon,
    FolderOpen as RevealIcon, Download as DownloadIcon,
} from 'lucide-react';
import Tooltip from '../Tooltip';
import GenerationWaveform from '../GenerationWaveform';
import api from '../../api';
import { TIPS } from '../../tooltips';
import { generatedFragmentsWindowStyles as fragStyles } from '../../theme';

/**
 * The bent / clean takes, as rows of the Generated Fragments list: round
 * play/stop, title, bar waveform with playhead, info tooltip, and
 * show-in-folder (download on Docker/web).
 *
 * One take plays at a time, and switching takes mid-playback carries the
 * position over — that is what makes it an A/B: the ear compares the same
 * moment, bent against clean.
 *
 * The takes play level-matched: each blob is decoded once, its RMS taken,
 * and the louder take is turned down to the quieter one. Louder reads as
 * better, so without this the A/B compares loudness, not the bend
 * (measured 4 Nov 2026: the backend's old boost made every board contact
 * play 3-7 dB above its clean reference). The files on disk are untouched.
 *
 * takes: [{ key, title, titleColor, color, url, blob, filename, seed, body }]
 * autoPlay: { key, token } — play that take as soon as it lands; a new
 *   token replays.
 * silent / onPlay: the player and the takes never sound together: `silent`
 *   (the player started) stops the takes, and playing one calls `onPlay`.
 */
export default function BendTakes({ takes, isDocker = false, onMessage, autoPlay = null, compact = false, silent = false, onPlay }) {
    const audioRefs = useRef({});
    const [playing, setPlaying] = useState(null);      // take key
    const [time, setTime] = useState(0);
    const [durations, setDurations] = useState({});
    // RMS per take url (0-1 linear), from decoding the blob once.
    const [levels, setLevels] = useState({});
    const audioCtxRef = useRef(null);

    // A replaced take (new generation) stops if it was the one playing.
    const urls = takes.map(t => `${t.key}:${t.url}`).join('|');
    useEffect(() => {
        setPlaying(p => (p && takes.some(t => t.key === p) ? p : null));
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [urls]);

    // Measure every new take's level.
    useEffect(() => {
        let live = true;
        takes.forEach((t) => {
            if (!t.blob || !t.url || levels[t.url] !== undefined) return;
            try {
                audioCtxRef.current ??= new (window.AudioContext || window.webkitAudioContext)();
                const ctx = audioCtxRef.current;
                t.blob.arrayBuffer()
                    .then(buf => ctx.decodeAudioData(buf))
                    .then((ab) => {
                        let sum = 0, n = 0;
                        for (let c = 0; c < ab.numberOfChannels; c++) {
                            const d = ab.getChannelData(c);
                            for (let i = 0; i < d.length; i++) sum += d[i] * d[i];
                            n += d.length;
                        }
                        const rms = n ? Math.sqrt(sum / n) : 0;
                        if (live) setLevels(prev => ({ ...prev, [t.url]: rms }));
                    })
                    .catch(() => { if (live) setLevels(prev => ({ ...prev, [t.url]: null })); });
            } catch {
                setLevels(prev => ({ ...prev, [t.url]: null }));
            }
        });
        return () => { live = false; };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [urls]);

    // Playback gain per take: the louder one comes down to the quieter.
    const measured = takes.map(t => levels[t.url]).filter(v => typeof v === 'number' && v > 1e-5);
    const target = measured.length > 1 ? Math.min(...measured) : null;
    const gainOf = (t) => {
        const v = levels[t.url];
        if (target === null || typeof v !== 'number' || v <= 1e-5) return 1;
        return Math.min(1, target / v);
    };
    useEffect(() => {
        takes.forEach((t) => {
            const el = audioRefs.current[t.key];
            if (el) el.volume = gainOf(t);
        });
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [urls, levels]);
    const db = (v) => `${(20 * Math.log10(Math.max(v, 1e-6))).toFixed(1)} dBFS`;

    const toggle = (key) => {
        const audio = audioRefs.current[key];
        if (!audio) return;
        if (!audio.paused) {
            audio.pause();
            audio.currentTime = 0;
            setPlaying(null);
            setTime(0);
            return;
        }
        play(key);
    };

    const play = (key) => {
        const audio = audioRefs.current[key];
        if (!audio) return;
        let from = 0;
        Object.entries(audioRefs.current).forEach(([k, el]) => {
            if (!el || k === key) return;
            if (!el.paused) from = el.currentTime;
            el.pause();
            el.currentTime = 0;
        });
        audio.currentTime = Number.isFinite(audio.duration)
            ? Math.min(from, Math.max(0, audio.duration - 0.05)) : from;
        onPlay?.();
        setPlaying(key);
        setTime(audio.currentTime);
        Promise.resolve(audio.play()).catch((err) => {
            if (err?.name !== 'AbortError') console.warn('Bend take play failed:', err);
            setPlaying(p => (p === key ? null : p));
        });
    };

    useEffect(() => {
        if (!autoPlay?.key) return;
        const audio = audioRefs.current[autoPlay.key];
        if (!audio) return;
        // A fresh take starts from the top, not from the previous one's position.
        Object.values(audioRefs.current).forEach((el) => {
            if (el) { el.pause(); el.currentTime = 0; }
        });
        play(autoPlay.key);
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [autoPlay?.token]);

    useEffect(() => {
        if (silent) Object.values(audioRefs.current).forEach(el => el?.pause());
    }, [silent]);

    const reveal = (t) => {
        api.post('/api/reveal-fragment', { filename: t.filename })
            .then((res) => {
                if (res.data?.success === false && res.data?.message) onMessage?.(res.data.message);
            })
            .catch(() => onMessage?.(`Could not reveal ${t.filename}.`));
    };
    const download = (t) => {
        const a = document.createElement('a');
        a.href = t.url;
        a.download = t.filename || 'fragment.wav';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    };

    return (
        <List sx={{ ...fragStyles.listRoot, flex: 'none', overflow: 'visible', mb: 1.5 }}>
            {takes.map((t) => {
                const isPlaying = playing === t.key;
                const b = t.body || {};
                const level = levels[t.url];
                const gain = gainOf(t);
                const info = [
                    `Seed: ${t.seed}`,
                    typeof level === 'number'
                        ? `Level: ${db(level)} RMS${gain < 0.999
                            ? ` · played ${(20 * Math.log10(gain)).toFixed(1)} dB down to match the other take`
                            : ''}`
                        : null,
                    b.model_id ? `Model: ${b.model_id}` : null,
                    b.steps ? `Steps: ${b.steps}` : null,
                    b.duration ? `Duration: ${b.duration}s` : null,
                    b.prompt ? `Prompt: ${b.prompt}` : null,
                ].filter(Boolean).join('\n');
                return (
                    <ListItem key={t.key} sx={fragStyles.listItem}>
                        <IconButton
                            size="small"
                            onClick={() => toggle(t.key)}
                            aria-label={isPlaying ? `Stop ${t.title}` : `Play ${t.title}`}
                            sx={fragStyles.playPauseButton(isPlaying)}
                        >
                            {isPlaying ? <StopIcon size={16} /> : <PlayIcon size={16} />}
                        </IconButton>
                        <Box sx={fragStyles.fragmentMeta}>
                            <Typography variant="body2" sx={fragStyles.fragmentPrompt}>
                                <Box component="span" sx={{ color: t.titleColor || 'text.primary' }}>
                                    {t.title}
                                </Box>
                                <Box component="span" sx={{ color: 'text.secondary', fontWeight: 400 }}>
                                    {` · seed ${t.seed}`}
                                </Box>
                            </Typography>
                        </Box>
                        {/* Same slot width as a Generated Fragments row, so
                            the waveform reads the same (thin bars). */}
                        <Box sx={compact ? { display: 'flex', flex: 1, minWidth: 90 } : { display: 'flex', width: { xs: 140, sm: 200 }, flexShrink: 0 }}>
                            <GenerationWaveform
                                blob={t.blob}
                                audioUrl={t.url}
                                filename={t.filename || 'fragment.wav'}
                                currentTime={isPlaying ? time : 0}
                                duration={durations[t.key] || 0}
                                color={t.color}
                            />
                        </Box>
                        <Tooltip
                            title={<Box component="span" sx={{ whiteSpace: 'pre-line' }}>{info}</Box>}
                            arrow placement="top"
                        >
                            <Box component="span" sx={fragStyles.fragmentInfoIcon}>
                                <InfoIcon size={14} />
                            </Box>
                        </Tooltip>
                        {t.filename && (
                            <Tooltip title={isDocker ? TIPS.fragments.download : TIPS.fragments.revealInFolder}
                                     placement="top" arrow>
                                <IconButton
                                    size="small"
                                    onClick={() => (isDocker ? download(t) : reveal(t))}
                                    aria-label={isDocker ? 'Download fragment' : 'Show in folder'}
                                    sx={{ color: 'text.disabled', '&:hover': { color: 'primary.main', bgcolor: 'action.hover' } }}
                                >
                                    {isDocker ? <DownloadIcon size={16} /> : <RevealIcon size={16} />}
                                </IconButton>
                            </Tooltip>
                        )}
                        <audio
                            key={t.url}
                            ref={(el) => {
                                if (el) audioRefs.current[t.key] = el;
                                else delete audioRefs.current[t.key];
                            }}
                            src={t.url}
                            preload="auto"
                            onCanPlay={(e) => { e.target.volume = gainOf(t); }}
                            onLoadedMetadata={(e) => {
                                const d = e.target.duration;
                                setDurations(prev => ({ ...prev, [t.key]: Number.isFinite(d) ? d : 0 }));
                            }}
                            onTimeUpdate={(e) => { if (isPlaying) setTime(e.target.currentTime); }}
                            // Functional: the take being switched away from
                            // fires its pause after the new one took over.
                            onPause={() => setPlaying(p => (p === t.key ? null : p))}
                            onEnded={() => {
                                setPlaying(p => (p === t.key ? null : p));
                                setTime(0);
                            }}
                            style={fragStyles.hiddenAudio}
                        />
                    </ListItem>
                );
            })}
        </List>
    );
}
