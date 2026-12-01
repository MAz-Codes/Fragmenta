import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
    Alert,
    Box,
    Button,
    CircularProgress,
    Dialog,
    DialogActions,
    DialogContent,
    IconButton,
    InputBase,
    ToggleButton,
    ToggleButtonGroup,
    Typography,
} from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { Pause as PauseIcon, Play as PlayIcon, X as CloseIcon } from 'lucide-react';
import api from '../api';
import { extractError } from '../utils/errors';

/**
 * Slice a clip by eye and ear (mockup approved 1 Dec,
 * https://claude.ai/artifact/KWkZXGxh3zNfeviSjX8ysC).
 *
 * The waveform shows the whole clip. Click it to drop a cut, drag a cut to
 * move it, double-click a cut to remove it; the pieces between cuts are
 * tinted in turn and each has a play chip. The ruler under the wave plays
 * from where you click. "Place cuts for me" asks the backend where evenly
 * spaced cuts would land (exactly, on a hit, or in a quiet spot), and you can
 * move them after. One button cuts at every cut point.
 */

const PEAK_COUNT = 500;
const MIN_GAP = 0.25;      // seconds kept between two cuts, and from either end
const SNAP_RADIUS = 0.75;  // a click this close to a cut doesn't add another

const SNAPS = [
    { id: 'hard', label: 'Exactly' },
    { id: 'transient', label: 'On a hit' },
    { id: 'silence', label: 'In a quiet spot' },
];

const fmt = (t) => {
    if (!Number.isFinite(t)) return '–';
    const m = Math.floor(t / 60);
    const s = t - m * 60;
    return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
};
const round1 = (v) => Math.round(v * 10) / 10;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export default function SliceDialog({ open, projectName, fileName, onClose, onSliced }) {
    const theme = useTheme();
    const f = theme.palette.fragmenta;
    const mains = theme.palette.perf.channels;
    const tints = theme.palette.perf.laneTints;

    const [peaks, setPeaks] = useState(null);
    const [duration, setDuration] = useState(null);
    const [cuts, setCuts] = useState([]);
    const [every, setEvery] = useState('30');
    const [snap, setSnap] = useState('hard');
    const [overlap, setOverlap] = useState('0');
    const [hover, setHover] = useState(null);
    const [drag, setDrag] = useState(null);
    const [pos, setPos] = useState(0);
    const [playing, setPlaying] = useState(false);
    const [placing, setPlacing] = useState(false);
    const [busy, setBusy] = useState(false);
    const [dialogError, setDialogError] = useState('');

    const audioRef = useRef(null);
    const stopAtRef = useRef(null);
    const rafRef = useRef(null);
    const trackRef = useRef(null);
    const canvasRef = useRef(null);
    const movedRef = useRef(false);

    const clipUrl = projectName && fileName
        ? `/api/projects/${encodeURIComponent(projectName)}/clip/${encodeURIComponent(fileName)}`
        : null;

    // ---- load ---------------------------------------------------------------
    useEffect(() => {
        if (!open) return undefined;
        setPeaks(null);
        setDuration(null);
        setCuts([]);
        setEvery('30');
        setSnap('hard');
        setOverlap('0');
        setHover(null);
        setDrag(null);
        setPos(0);
        setPlaying(false);
        setDialogError('');
        if (!clipUrl) return undefined;
        let cancelled = false;
        api.get(`${clipUrl}/peaks?n=${PEAK_COUNT}`)
            .then(({ data }) => {
                if (cancelled) return;
                setPeaks(Array.isArray(data?.peaks) ? data.peaks : []);
                setDuration(data?.duration || null);
            })
            .catch((e) => { if (!cancelled) setDialogError(extractError(e, 'Could not read the clip')); });
        return () => { cancelled = true; };
    }, [open, clipUrl]);

    // ---- playback -----------------------------------------------------------
    const stopTicking = () => {
        if (rafRef.current) cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
    };
    const pause = useCallback(() => {
        const a = audioRef.current;
        if (a) a.pause();
        stopTicking();
        stopAtRef.current = null;
        setPlaying(false);
    }, []);

    const tick = useCallback(() => {
        const a = audioRef.current;
        if (!a) return;
        const t = a.currentTime;
        if (stopAtRef.current != null && t >= stopAtRef.current) {
            a.pause();
            a.currentTime = stopAtRef.current;
            setPos(stopAtRef.current);
            stopAtRef.current = null;
            setPlaying(false);
            stopTicking();
            return;
        }
        setPos(t);
        rafRef.current = requestAnimationFrame(tick);
    }, []);

    const playFrom = useCallback((from, stopAt = null) => {
        const a = audioRef.current;
        if (!a || !clipUrl) return;
        if (!a.src) a.src = `${clipUrl}/audio`;
        stopAtRef.current = stopAt;
        const start = () => {
            a.currentTime = from;
            setPos(from);
            a.play().then(() => {
                setPlaying(true);
                stopTicking();
                rafRef.current = requestAnimationFrame(tick);
            }).catch(() => setPlaying(false));
        };
        if (a.readyState >= 1) start();
        else a.addEventListener('loadedmetadata', start, { once: true });
    }, [clipUrl, tick]);

    // Closing (or switching clip) stops the sound and forgets the source.
    useEffect(() => {
        if (open) return undefined;
        pause();
        const a = audioRef.current;
        if (a) { a.removeAttribute('src'); a.load(); }
        return undefined;
    }, [open, pause]);
    useEffect(() => () => stopTicking(), []);

    const togglePlay = () => {
        if (playing) { pause(); return; }
        playFrom(duration && pos >= duration - 0.05 ? 0 : pos);
    };

    // ---- the wave -------------------------------------------------------------
    const sorted = [...cuts].sort((a, b) => a - b);
    const bounds = duration ? [0, ...sorted, duration] : [];
    const pieceOf = (t) => {
        let k = 0;
        while (k < sorted.length && sorted[k] <= t) k++;
        return k;
    };

    useLayoutEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || !peaks || !duration) return;
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (!(w > 0 && h > 0)) return;
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
        const g = canvas.getContext('2d');
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, w, h);
        const barW = 3;
        const gap = 1.5;
        const n = Math.max(1, Math.floor(w / (barW + gap)));
        const mid = h / 2;
        for (let i = 0; i < n; i++) {
            const x = (i / n) * (peaks.length - 1);
            const k = Math.floor(x);
            const fr = x - k;
            const v = (peaks[k] || 0) * (1 - fr) + (peaks[Math.min(peaks.length - 1, k + 1)] || 0) * fr;
            const amp = Math.max(1.5, v * (h / 2 - 2));
            const t = ((i + 0.5) / n) * duration;
            g.fillStyle = mains[pieceOf(t) % 4];
            g.beginPath();
            const bx = i * (barW + gap);
            if (g.roundRect) g.roundRect(bx, mid - amp, barW, amp * 2, 1.5);
            else g.rect(bx, mid - amp, barW, amp * 2);
            g.fill();
        }
    // pieceOf depends on the cuts; redraw when they change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [peaks, duration, cuts, mains]);

    const timeAt = (clientX, el) => {
        const r = el.getBoundingClientRect();
        return clamp(((clientX - r.left) / r.width) * duration, 0, duration);
    };

    const onTrackMove = (e) => {
        if (!duration) return;
        const t = timeAt(e.clientX, e.currentTarget);
        if (drag != null) {
            const i = drag;
            const lo = (i > 0 ? sorted[i - 1] : 0) + MIN_GAP;
            const hi = (i < sorted.length - 1 ? sorted[i + 1] : duration) - MIN_GAP;
            const next = [...sorted];
            next[i] = round1(clamp(t, lo, hi));
            movedRef.current = true;
            setCuts(next);
        } else {
            setHover(t);
        }
    };
    const onTrackClick = (e) => {
        if (!duration) return;
        if (movedRef.current) { movedRef.current = false; return; }
        const t = round1(timeAt(e.clientX, e.currentTarget));
        if (t < MIN_GAP || t > duration - MIN_GAP) return;
        if (sorted.some((c) => Math.abs(c - t) < SNAP_RADIUS)) return;
        setCuts([...sorted, t].sort((a, b) => a - b));
    };
    // Dragging keeps going outside the track until the button comes up.
    useEffect(() => {
        if (drag == null) return undefined;
        const el = trackRef.current;
        const move = (e) => onTrackMove({ clientX: e.clientX, currentTarget: el });
        const up = () => setDrag(null);
        window.addEventListener('pointermove', move);
        window.addEventListener('pointerup', up);
        return () => {
            window.removeEventListener('pointermove', move);
            window.removeEventListener('pointerup', up);
        };
    });

    const onRulerClick = (e) => {
        if (!duration) return;
        const t = timeAt(e.clientX, e.currentTarget);
        if (playing) playFrom(t);
        else setPos(t);
    };

    // ---- automatic placement ------------------------------------------------
    const placeCuts = async () => {
        const target = parseFloat(every);
        if (!(target > 0)) { setDialogError('Set how far apart the cuts go, in seconds.'); return; }
        setPlacing(true);
        setDialogError('');
        try {
            const { data } = await api.post(`${clipUrl}/slice/suggest`, { target_duration: target, strategy: snap });
            const placed = (data?.cuts || []).map(round1);
            setCuts(placed);
            if (!placed.length) setDialogError(`The clip is shorter than ${target} s, so there's nothing to place.`);
        } catch (e) {
            setDialogError(extractError(e, 'Could not place the cuts'));
        } finally {
            setPlacing(false);
        }
    };

    // ---- cut ----------------------------------------------------------------
    const lens = bounds.slice(1).map((b, i) => b - bounds[i]);
    const nPieces = sorted.length ? sorted.length + 1 : 0;
    const overlapSec = Math.max(0, parseFloat(overlap) || 0);
    const shortest = lens.length ? Math.min(...lens) : 0;
    const overlapTooBig = nPieces > 1 && overlapSec >= shortest;
    const tiny = lens.map((l, i) => (l < 1 ? i + 1 : 0)).filter(Boolean);

    const submit = async () => {
        pause();
        setBusy(true);
        setDialogError('');
        try {
            await api.post(`${clipUrl}/slice`, { cut_points: sorted, overlap_sec: overlapSec });
            await onSliced();
            onClose();
        } catch (e) {
            setDialogError(extractError(e, 'Slice failed'));
        } finally {
            setBusy(false);
        }
    };

    let summary = 'No cuts yet';
    let detail = 'Click the wave where a piece should end, or let Fragmenta place the cuts.';
    if (nPieces > 1) {
        summary = `${nPieces} pieces · ${Math.min(...lens).toFixed(1)}–${Math.max(...lens).toFixed(1)} s each`;
        detail = 'The original file is replaced by the pieces. Each keeps its annotation.';
        if (overlapSec > 0) detail = `Each piece after the first also takes the ${overlapSec} s before its cut. ${detail}`;
        if (tiny.length) detail = `Piece ${tiny.join(', ')} ${tiny.length > 1 ? 'are' : 'is'} under 1 s. ${detail}`;
        if (overlapTooBig) detail = `The overlap must be shorter than the shortest piece (${shortest.toFixed(1)} s).`;
    }

    // ---- layout -------------------------------------------------------------
    const pct = (t) => `${(t / (duration || 1)) * 100}%`;
    const ticks = (() => {
        if (!duration) return [];
        const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
        const step = steps.find((s) => duration / s <= 8) || 600;
        const out = [];
        for (let t = 0; t <= duration + 1e-6; t += step) out.push(t);
        return out;
    })();
    const playingPiece = playing ? pieceOf(pos) : -1;
    const fieldSx = {
        width: 72, height: 36, px: 1.5, borderRadius: 999, backgroundColor: f.control,
        '& input': { textAlign: 'right', fontVariantNumeric: 'tabular-nums' },
    };
    const capsSx = { fontSize: '0.6875rem', fontWeight: 600, letterSpacing: '0.08em', textTransform: 'uppercase', color: 'text.secondary' };

    return (
        <Dialog open={open} onClose={busy ? undefined : onClose} maxWidth="lg" fullWidth>
            <audio ref={audioRef} preload="metadata" onEnded={pause} />
            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, px: 3.5, pt: 3, pb: 1 }}>
                <Typography component="h2" variant="h5" sx={{ fontWeight: 600 }}>Slice</Typography>
                <Typography variant="body2" color="text.secondary" noWrap sx={{ minWidth: 0 }}>{fileName}</Typography>
                {duration != null && (
                    <Box component="span" sx={{ ...capsSx, letterSpacing: 0, textTransform: 'none', backgroundColor: f.control, borderRadius: 999, px: 1.25, py: 0.4 }}>
                        {fmt(duration)}
                    </Box>
                )}
                <Box sx={{ flex: 1 }} />
                <IconButton aria-label="Close" onClick={onClose} disabled={busy}><CloseIcon size={18} /></IconButton>
            </Box>

            <DialogContent sx={{ display: 'flex', flexDirection: 'column', gap: 2, pt: '8px !important' }}>
                <Box sx={{ position: 'relative', height: 210, borderRadius: '24px', backgroundColor: f.control }}>
                    {!peaks && !dialogError && (
                        <Box sx={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                            <CircularProgress size={24} />
                        </Box>
                    )}
                    <Box
                        ref={trackRef}
                        data-testid="slice-track"
                        onClick={onTrackClick}
                        onPointerMove={(e) => { if (drag == null) onTrackMove(e); }}
                        onPointerLeave={() => setHover(null)}
                        sx={{ position: 'absolute', left: 18, right: 18, top: 40, bottom: 40, cursor: drag != null ? 'ew-resize' : 'crosshair', userSelect: 'none', touchAction: 'none' }}
                    >
                        {duration != null && bounds.slice(1).map((b, i) => (
                            <Box key={`shade-${i}`} sx={{ position: 'absolute', top: -6, bottom: -6, left: pct(bounds[i]), width: pct(b - bounds[i]), backgroundColor: tints[i % 4], opacity: playingPiece === i ? 1 : 0.7 }} />
                        ))}
                        {duration != null && overlapSec > 0 && sorted.map((c) => (
                            <Box key={`lap-${c}`} aria-hidden sx={{ position: 'absolute', top: -6, bottom: -6, left: pct(Math.max(0, c - overlapSec)), width: pct(Math.min(overlapSec, c)), background: `repeating-linear-gradient(135deg, rgba(${f.inkRgb},0.16) 0 3px, transparent 3px 7px)` }} />
                        ))}
                        <Box component="canvas" ref={canvasRef} aria-hidden sx={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }} />

                        {hover != null && drag == null && duration != null && (
                            <Box aria-hidden sx={{ position: 'absolute', top: -34, bottom: -6, left: pct(hover), borderLeft: `2px dashed rgba(${f.inkRgb},0.45)`, pointerEvents: 'none' }}>
                                <Box component="span" sx={{ position: 'absolute', top: 0, left: 6, whiteSpace: 'nowrap', fontSize: '0.6875rem', fontWeight: 500, color: 'text.secondary', backgroundColor: f.surface, borderRadius: 999, px: 1, py: 0.25 }}>
                                    + Cut at {fmt(hover)}
                                </Box>
                            </Box>
                        )}

                        {duration != null && (
                            <Box aria-hidden sx={{ position: 'absolute', top: -6, bottom: -6, left: pct(pos), width: 2, ml: '-1px', backgroundColor: 'text.primary', pointerEvents: 'none' }} />
                        )}

                        {sorted.map((c, i) => (
                            <Box key={`cut-${i}`} sx={{ position: 'absolute', top: -34, bottom: -6, left: pct(c), width: 0 }}>
                                <Box sx={{ position: 'absolute', top: 26, bottom: 0, left: -1, width: 2, backgroundColor: 'text.primary', pointerEvents: 'none' }} />
                                <Box
                                    component="button"
                                    type="button"
                                    aria-label={`Cut at ${fmt(c)}. Drag to move, double-click to remove.`}
                                    onPointerDown={(e) => { e.stopPropagation(); e.preventDefault(); movedRef.current = false; setHover(null); setDrag(i); }}
                                    onClick={(e) => e.stopPropagation()}
                                    onDoubleClick={(e) => { e.stopPropagation(); setDrag(null); setCuts(sorted.filter((_, k) => k !== i)); }}
                                    sx={{ position: 'absolute', top: 0, left: 0, transform: 'translateX(-50%)', height: 24, minWidth: 64, border: 'none', borderRadius: 999, backgroundColor: 'text.primary', color: f.surface, fontFamily: 'inherit', fontSize: '0.6875rem', fontWeight: 600, px: 1.25, cursor: 'ew-resize', whiteSpace: 'nowrap' }}
                                >
                                    {fmt(c)}
                                </Box>
                            </Box>
                        ))}

                        {duration != null && nPieces > 1 && bounds.slice(1).map((b, i) => {
                            const a = bounds[i];
                            const wide = (b - a) / duration > 0.075;
                            if (!wide) return null;
                            return (
                                <Box
                                    key={`chip-${i}`}
                                    component="button"
                                    type="button"
                                    aria-label={`Play piece ${i + 1}, ${(b - a).toFixed(1)} seconds`}
                                    onClick={(e) => { e.stopPropagation(); playFrom(a, b); }}
                                    sx={{ position: 'absolute', bottom: -34, left: pct(a), ml: '6px', height: 22, border: 'none', borderRadius: 999, backgroundColor: playingPiece === i ? mains[i % 4] : f.surface, color: 'text.primary', fontFamily: 'inherit', fontSize: '0.6875rem', fontWeight: 600, px: 1.1, cursor: 'pointer', whiteSpace: 'nowrap', display: 'flex', alignItems: 'center', gap: 0.6 }}
                                >
                                    <PlayIcon size={9} fill="currentColor" />
                                    {i + 1} · {(b - a).toFixed(1)} s
                                </Box>
                            );
                        })}
                    </Box>
                </Box>

                <Box
                    component="button"
                    type="button"
                    aria-label="Time ruler. Click to play from that point."
                    onClick={onRulerClick}
                    sx={{ position: 'relative', display: 'block', height: 18, mx: '18px', mt: -1.5, p: 0, border: 'none', background: 'transparent', cursor: 'pointer' }}
                >
                    {ticks.map((t) => (
                        <Box key={t} component="span" sx={{ position: 'absolute', top: 0, left: pct(t), transform: 'translateX(-50%)', fontSize: '0.6875rem', color: 'text.disabled', fontVariantNumeric: 'tabular-nums' }}>
                            {fmt(t).replace('.0', '')}
                        </Box>
                    ))}
                </Box>

                <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.75 }}>
                    <IconButton
                        aria-label={playing ? 'Pause' : 'Play'}
                        onClick={togglePlay}
                        disabled={!duration}
                        sx={{ width: 44, height: 44, backgroundColor: f.accents.cool, color: 'text.primary', '&:hover': { backgroundColor: f.accents.cool } }}
                    >
                        {playing ? <PauseIcon size={16} fill="currentColor" /> : <PlayIcon size={16} fill="currentColor" />}
                    </IconButton>
                    <Typography sx={{ fontWeight: 600, fontSize: '1.05rem', fontVariantNumeric: 'tabular-nums' }}>
                        {fmt(pos)}
                        <Box component="span" sx={{ color: 'text.disabled', fontWeight: 500 }}> / {fmt(duration)}</Box>
                    </Typography>
                    <Box sx={{ flex: 1 }} />
                    <Typography variant="body2" color="text.secondary">
                        Click the wave to add a cut · drag a cut to move it · double-click a cut to remove it
                    </Typography>
                </Box>

                <Box sx={{ backgroundColor: f.section, borderRadius: '24px', px: 2.5, py: 2, display: 'flex', alignItems: 'center', gap: 2, flexWrap: 'wrap' }}>
                    <Typography component="span" sx={capsSx}>Place cuts for me</Typography>
                    <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: 1, typography: 'body2', color: 'text.secondary' }}>
                        Every
                        <InputBase value={every} onChange={(e) => setEvery(e.target.value)} inputProps={{ inputMode: 'decimal', 'aria-label': 'Seconds between cuts' }} sx={fieldSx} />
                        s
                    </Box>
                    <ToggleButtonGroup value={snap} exclusive size="small" onChange={(_, v) => v && setSnap(v)} aria-label="Where each cut lands">
                        {SNAPS.map((s) => <ToggleButton key={s.id} value={s.id}>{s.label}</ToggleButton>)}
                    </ToggleButtonGroup>
                    <Box component="label" sx={{ display: 'flex', alignItems: 'center', gap: 1, typography: 'body2', color: 'text.secondary' }}>
                        Overlap
                        <InputBase value={overlap} onChange={(e) => setOverlap(e.target.value)} inputProps={{ inputMode: 'decimal', 'aria-label': 'Overlap in seconds' }} sx={{ ...fieldSx, width: 64 }} />
                        s
                    </Box>
                    <Box sx={{ flex: 1 }} />
                    <Button variant="text" onClick={() => setCuts([])} disabled={!cuts.length || busy}>Clear cuts</Button>
                    <Button variant="outlined" onClick={placeCuts} disabled={!duration || placing || busy}>
                        {placing ? 'Placing…' : 'Place cuts'}
                    </Button>
                </Box>

                {dialogError && <Alert severity="error">{dialogError}</Alert>}
            </DialogContent>

            <DialogActions sx={{ px: 3.5, pb: 3, gap: 1 }}>
                <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.25, mr: 'auto', minWidth: 0 }}>
                    <Typography sx={{ fontWeight: 600 }}>{summary}</Typography>
                    <Typography variant="caption" color={overlapTooBig ? 'error' : 'text.secondary'}>{detail}</Typography>
                </Box>
                <Button onClick={onClose} disabled={busy}>Cancel</Button>
                <Button variant="contained" onClick={submit} disabled={busy || nPieces < 2 || overlapTooBig}>
                    {busy ? 'Slicing…' : nPieces > 1 ? `Cut into ${nPieces} pieces` : 'Cut'}
                </Button>
            </DialogActions>
        </Dialog>
    );
}
