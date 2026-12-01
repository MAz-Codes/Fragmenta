import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
    Accordion,
    AccordionDetails,
    AccordionSummary,
    Alert,
    Autocomplete,
    Box,
    Button,
    ButtonBase,
    Checkbox,
    Chip,
    CircularProgress,
    Collapse,
    Dialog,
    DialogActions,
    DialogContent,
    DialogTitle,
    FormControl,
    FormControlLabel,
    IconButton,
    InputLabel,
    LinearProgress,
    MenuItem,
    Paper,
    Portal,
    Radio,
    RadioGroup,
    Select,
    Snackbar,
    Stack,
    Switch,
    Table,
    TableBody,
    TableCell,
    TableContainer,
    TableHead,
    TableRow,
    TextField,
    Typography,
    useTheme,
} from '@mui/material';
import { TIPS } from '../tooltips';
import Tooltip from './Tooltip';
import {
    ChevronDown as ChevronDownIcon,
    FolderOpenIcon,
    PlusIcon,
    WandSparkles,
    SaveIcon,
    Database as Database,
    DatabaseZap as DatasetIcon,
    Square as StopIcon,
    Trash2 as TrashIcon,
    Play as PlayIcon,
    Pause as PauseIcon,
    Scissors as ScissorsIcon,
    Music as MusicIcon,
    Activity as HealthIcon,
    X as CloseIcon,
    TextCursorInput,
    FileText as FileTextIcon,
    Undo2,
    Tags as TagsIcon,
} from 'lucide-react';
import api from '../api';
import PreEncodeProgress from './PreEncodeProgress';
import AnnotationImportDialog, { ANNOTATION_FILE_TYPES } from './AnnotationImportDialog';
import { extractError } from '../utils/errors';
import { paintWave } from '../utils/performanceAudio';
import { appStyles, datasetStyles, waveColor } from '../theme';

// Shared caveat for the switch/close confirms — the edits aren't lost, they
// just aren't durable yet, and that distinction is the whole point of asking.
const UNSAVED_WARNING =
    "They'll stay in memory until you reload the project — but a backend restart will lose them.";

/**
 * DatasetPrep — sidecar-native dataset surface with a buffered editing model.
 *
 * One page, no modes. Pick or create a project. The dataset folder on disk
 * is the *committed* state. Edits, auto-annotate output, and just-ingested
 * audio all live in an in-memory session until the user explicitly hits
 * Save (writes a draft) or Commit (writes .txt sidecars).
 */
export default function DatasetPrep({ onOpenCheckpointManager, isDocker = false }) {
    const [projects, setProjects] = useState([]);
    const [selectedName, setSelectedName] = useState(() => {
        try { return window.localStorage.getItem('fragmenta.datasetPrep.lastProject') || ''; }
        catch { return ''; }
    });
    const [project, setProject] = useState(null);
    const [createOpen, setCreateOpen] = useState(false);
    const [loadOpen, setLoadOpen] = useState(false);
    const [ingestOpen, setIngestOpen] = useState(false);
    const [sliceTarget, setSliceTarget] = useState(null);  // file_name or null
    const [annotationFile, setAnnotationFile] = useState(null);  // File being imported, or null
    // Single confirm-dialog state powering destructive actions. Mirrors the
    // Free GPU / Start Fresh confirm style from App.js — replaces the
    // browser-native window.confirm() prompts so the UX is consistent.
    const [confirm, setConfirm] = useState(null);
    const [confirmBusy, setConfirmBusy] = useState(false);
    const [error, setError] = useState('');

    const [errorCode, setErrorCode] = useState('');
    const [errorExtra, setErrorExtra] = useState(null);
    const [annotateJob, setAnnotateJob] = useState(null);
    // True from the moment an annotate button is clicked until the POST
    // resolves. The POST is not instant — on the Rich tier it blocks while
    // the CLAP model loads (many seconds on first run) — and without this
    // flag the user got zero feedback until the progress bar showed up.
    const [annotateStarting, setAnnotateStarting] = useState(false);
    const [notice, setNotice] = useState(null);  // { severity, message } | null
    // Phase 6 — pre-encoded latents
    const [preEncodeJob, setPreEncodeJob] = useState(null);
    const [tier, setTier] = useState(() => {
        try { return window.localStorage.getItem('fragmenta.datasetPrep.tier') || 'basic'; }
        catch { return 'basic'; }
    });
    const [skipExisting, setSkipExisting] = useState(true);

    const pollHandleRef = useRef(null);
    const preEncodePollRef = useRef(null);
    // Cancellation token for the self-rescheduling poll chains. Clearing the
    // pending timeout on project switch isn't enough: a poll request that is
    // already in flight resolves AFTER the cleanup, setState's the OLD
    // project's job onto the new project's UI, and re-arms its chain with the
    // captured old name — two pollers then run forever. Bumping the epoch
    // makes the resolved callback drop its result instead.
    const pollEpochRef = useRef(0);
    const isAnnotating = annotateJob?.state === 'running';
    // Buttons gray out for the whole click → POST → running window, not just
    // once the backend reports the job.
    const annotateBusy = annotateStarting || isAnnotating;
    const isPreEncoding = preEncodeJob?.state === 'running' || preEncodeJob?.state === 'queued';

    // --- Multi-row selection (for bulk Slice) -----------------------------
    // Set<string> of clip file_names. Reset whenever the active project
    // changes, since selections from a different project are meaningless.
    const [selectedFiles, setSelectedFiles] = useState(() => new Set());
    useEffect(() => { setSelectedFiles(new Set()); }, [selectedName]);

    const toggleSelected = useCallback((fileName) => {
        setSelectedFiles((prev) => {
            const next = new Set(prev);
            if (next.has(fileName)) next.delete(fileName);
            else next.add(fileName);
            return next;
        });
    }, []);
    const toggleSelectAll = useCallback((clips) => {
        setSelectedFiles((prev) => {
            const allNames = clips.map((c) => c.file_name);
            const allSelected = allNames.length > 0 && allNames.every((n) => prev.has(n));
            return allSelected ? new Set() : new Set(allNames);
        });
    }, []);
    const clearSelection = useCallback(() => setSelectedFiles(new Set()), []);

    // --- Per-row audio preview --------------------------------------------
    // One <audio> for the whole table. Rows just say "play me" / "pause";
    // the parent reconciles which file is loaded and where the playhead is.
    const audioRef = useRef(null);
    const [playingFile, setPlayingFile] = useState(null);
    const [playProgress, setPlayProgress] = useState(0);  // 0..1

    // Mirrors of the two values the seek handler needs. ClipRow is memoized and
    // deliberately ignores callback identity, so a handler closing over state
    // would go stale on rows that didn't re-render; reading refs keeps
    // handleSeek correct while letting it stay identity-stable.
    const playingFileRef = useRef(null);
    const selectedNameRef = useRef(selectedName);
    useEffect(() => { playingFileRef.current = playingFile; }, [playingFile]);
    useEffect(() => { selectedNameRef.current = selectedName; }, [selectedName]);
    // Which clip the <audio> element currently has loaded — lets a seek on an
    // already-loaded-but-paused clip resume in place instead of re-fetching.
    const loadedFileRef = useRef(null);
    // A seek requested before duration was known; applied on loadedmetadata.
    const pendingSeekRef = useRef(null);

    const stopPlayback = useCallback(() => {
        const audio = audioRef.current;
        if (audio) { audio.pause(); }
        pendingSeekRef.current = null;
        // The loaded src belongs to the project/clip we're leaving — forget it
        // so the next play or seek re-fetches instead of resuming a stale file.
        loadedFileRef.current = null;
        setPlayingFile(null);
        setPlayProgress(0);
    }, []);

    const handlePlayToggle = useCallback((fileName) => {
        if (!selectedName) return;
        const audio = audioRef.current;
        if (!audio) return;
        if (playingFile === fileName) {
            audio.pause();
            setPlayingFile(null);
            return;
        }
        const url = `/api/projects/${encodeURIComponent(selectedName)}/clip/${encodeURIComponent(fileName)}/audio`;
        audio.src = url;
        loadedFileRef.current = fileName;
        pendingSeekRef.current = null;
        setPlayProgress(0);
        setPlayingFile(fileName);
        audio.play().catch((err) => {
            if (isHandledPlayError(err)) return;
            setPlayingFile(null);
        });
    }, [selectedName, playingFile]);

    // Click / drag anywhere on a row's waveform to jump there. On a clip that
    // isn't playing this doubles as "start here", which is what you want when
    // you're auditioning a bench full of clips.
    const handleSeek = useCallback((fileName, fraction) => {
        const audio = audioRef.current;
        const projectName = selectedNameRef.current;
        if (!audio || !projectName) return;
        const frac = Math.min(1, Math.max(0, fraction));

        const applyNow = () => {
            const d = audio.duration;
            if (!d || !isFinite(d)) return false;
            // Nudge off the very end so a click on the last pixel doesn't fire
            // `ended` and snap the playhead back to zero.
            audio.currentTime = Math.min(frac * d, Math.max(0, d - 0.05));
            setPlayProgress(frac);
            return true;
        };

        if (loadedFileRef.current === fileName) {
            if (!applyNow()) pendingSeekRef.current = frac;
            if (audio.paused) {
                setPlayingFile(fileName);
                playingFileRef.current = fileName;
                audio.play().catch(() => {
                    setPlayingFile(null);
                    playingFileRef.current = null;
                });
            }
            return;
        }

        // A different clip (or none) is loaded: swap the source and start from
        // the clicked offset once metadata lands.
        audio.src = `/api/projects/${encodeURIComponent(projectName)}/clip/${encodeURIComponent(fileName)}/audio`;
        loadedFileRef.current = fileName;
        pendingSeekRef.current = frac;
        setPlayProgress(frac);
        setPlayingFile(fileName);
        playingFileRef.current = fileName;
        audio.play().catch((err) => {
            if (isHandledPlayError(err)) return;
            setPlayingFile(null);
            playingFileRef.current = null;
        });
    }, []);

    // Stop playback when the project changes — the audio element's src would
    // suddenly refer to a different project's file.
    useEffect(() => { stopPlayback(); }, [selectedName, stopPlayback]);

    const refreshProjects = useCallback(async () => {
        try {
            const { data } = await api.get('/api/projects');
            setProjects(data.projects || []);
        } catch (e) { setError(extractError(e, 'Failed to list projects')); }
    }, []);

    const [health, setHealth] = useState(null);
    const refreshHealth = useCallback(async (name) => {
        if (!name) { setHealth(null); return; }
        try {
            const { data } = await api.get(`/api/projects/${encodeURIComponent(name)}/health`);
            setHealth(data);
        } catch {
            // Non-fatal — strip just hides until next refresh.
            setHealth(null);
        }
    }, []);

    const refreshProject = useCallback(async (name) => {
        if (!name) { setProject(null); setHealth(null); return; }
        try {
            const { data } = await api.get(`/api/projects/${encodeURIComponent(name)}`);
            setProject(data);
            refreshHealth(name);
        } catch (e) {
            if (e?.response?.status === 404) {
                // Remembered project is gone (deleted, or this is a different
                // install sharing the same webview storage): drop it quietly
                // so the next launch doesn't try again.
                try { window.localStorage.removeItem('fragmenta.datasetPrep.lastProject'); } catch {}
                setSelectedName('');
                setProject(null);
                setHealth(null);
                await refreshProjects();
                return;
            }
            setError(extractError(e, 'Failed to load project'));
        }
    }, [refreshProjects, refreshHealth]);

    useEffect(() => { refreshProjects(); }, [refreshProjects]);

    const pollAnnotateStatus = useCallback(async function poll(name) {
        const epoch = pollEpochRef.current;
        try {
            const { data } = await api.get(`/api/projects/${encodeURIComponent(name)}/annotate/status`);
            if (epoch !== pollEpochRef.current) return;  // project switched mid-flight
            setAnnotateJob(data.job);
            if (data.job.state === 'done') {
                await refreshProject(name);
                return;
            }
            if (data.job.state === 'error') {
                setError(data.job.error || 'Annotation failed');
                return;
            }
            // Only keep polling while the backend is actively annotating. Other
            // states ('idle', 'cancelled', missing) terminate the loop so a
            // freshly-mounted tab doesn't poll forever for a non-existent job.
            if (data.job.state === 'running') {
                pollHandleRef.current = window.setTimeout(() => poll(name), 500);
            }
        } catch (e) {
            // 404 = the project itself is missing; refreshProject handles that
            // without an error, and this poll races it on startup.
            if (e?.response?.status === 404) return;
            if (epoch === pollEpochRef.current) setError(extractError(e, 'Status poll failed'));
        }
    }, [refreshProject]);

    // Phase 6 — pre-encode polling. Same survives-tab-switch shape as the
    // annotate poller above.
    const pollPreEncodeStatus = useCallback(async function poll(name) {
        const epoch = pollEpochRef.current;
        try {
            const { data } = await api.get(`/api/projects/${encodeURIComponent(name)}/pre-encode/status`);
            if (epoch !== pollEpochRef.current) return;  // project switched mid-flight
            setPreEncodeJob(data.job);
            if (data.job.state === 'complete') {
                refreshProject(name);
                return;
            }
            if (data.job.state === 'failed') {
                setError(data.job.error || 'Pre-encoding failed');
                return;
            }
            if (data.job.state === 'running' || data.job.state === 'queued') {
                preEncodePollRef.current = window.setTimeout(() => poll(name), 750);
            }
        } catch (e) { /* non-fatal — bar just freezes */ }
    }, [refreshProject]);

    useEffect(() => {
        if (selectedName) {
            try { window.localStorage.setItem('fragmenta.datasetPrep.lastProject', selectedName); } catch {}
            refreshProject(selectedName);
            // Re-bootstrap progress polling on (re)mount or project switch, so
            // the progress strip survives tab changes while a job runs.
            pollAnnotateStatus(selectedName);
            pollPreEncodeStatus(selectedName);
        } else {
            setProject(null);
            setAnnotateJob(null);
            setPreEncodeJob(null);
        }
        return () => {
            // Invalidate in-flight poll promises (they check the epoch on
            // resolve) in addition to clearing the scheduled timeouts.
            pollEpochRef.current += 1;
            if (pollHandleRef.current) {
                window.clearTimeout(pollHandleRef.current);
                pollHandleRef.current = null;
            }
            if (preEncodePollRef.current) {
                window.clearTimeout(preEncodePollRef.current);
                preEncodePollRef.current = null;
            }
        };
    }, [selectedName, refreshProject, pollAnnotateStatus, pollPreEncodeStatus]);

    function changeTier(value) {
        setTier(value);
        try { window.localStorage.setItem('fragmenta.datasetPrep.tier', value); } catch {}
    }

    function trySelectProject(nextName) {
        // Confirm before switching if there are unsaved or uncommitted edits.
        if (project && (project.dirty || project.has_unsaved_changes) && nextName !== project.name) {
            setConfirm({
                title: 'Switch project',
                body: `“${project.name}” has unsaved or uncommitted changes. Switch anyway?`,
                warning: UNSAVED_WARNING,
                confirmLabel: 'Switch',
                busyLabel: 'Switching…',
                onConfirm: () => { setSelectedName(nextName); },
            });
            return;
        }
        setSelectedName(nextName);
    }

    function closeProjectNow() {
        stopPlayback();
        setSelectedName('');
        try { window.localStorage.removeItem('fragmenta.datasetPrep.lastProject'); } catch {}
    }

    function handleCloseProject() {
        // Unload the current project — nothing on disk is touched. The
        // workbench returns to the empty no-project state.
        if (!project) return;
        if (project.dirty || project.has_unsaved_changes) {
            setConfirm({
                title: 'Close project',
                body: `“${project.name}” has unsaved or uncommitted changes. Close anyway?`,
                warning: UNSAVED_WARNING,
                confirmLabel: 'Close',
                busyLabel: 'Closing…',
                onConfirm: () => { closeProjectNow(); },
            });
            return;
        }
        closeProjectNow();
    }

    async function handleAnnotate(scope /* "all" | [file_names] */, opts = {}) {
        if (!project || annotateBusy) return;
        setError(''); setErrorCode(''); setErrorExtra(null);
        setAnnotateStarting(true);
        try {
            const { data } = await api.post(`/api/projects/${encodeURIComponent(project.name)}/annotate`, {
                tier,
                scope: scope ?? 'all',
                skip_existing: opts.skip_existing ?? skipExisting,
            });
            // The 202 response carries the job snapshot — seed it directly so
            // the progress bar appears now instead of after the first poll.
            if (data?.job) setAnnotateJob(data.job);
            pollAnnotateStatus(project.name);
        } catch (e) {
            const body = e?.response?.data || {};
            setError(extractError(e, 'Failed to start annotation'));
            setErrorCode(body.code || '');
            setErrorExtra(body.install_command ? { install_command: body.install_command } : null);
        } finally {
            setAnnotateStarting(false);
        }
    }

    async function handleCancelAnnotate() {
        if (!project) return;
        try {
            await api.post(`/api/projects/${encodeURIComponent(project.name)}/annotate/cancel`);
        } catch (e) { setError(extractError(e, 'Cancel failed')); }
    }

    async function handleSave() {
        if (!project) return;
        setError('');
        try {
            const { data } = await api.post(`/api/projects/${encodeURIComponent(project.name)}/save`);
            setProject(data);
            setNotice({ severity: 'success', message: `Draft saved · ${data.clip_count} clips` });
        } catch (e) { setError(extractError(e, 'Save failed')); }
    }

    async function handleCancelPreEncode() {
        if (!project) return;
        try {
            await api.post(`/api/projects/${encodeURIComponent(project.name)}/pre-encode/cancel`);
        } catch (e) { setError(extractError(e, 'Cancel failed')); }
    }

    async function handleCommit() {
        if (!project) return;
        setError('');
        try {
            const { data } = await api.post(`/api/projects/${encodeURIComponent(project.name)}/commit`);
            setProject(data);
            await refreshProjects();
            // Pre-encoding is NOT offered here. The correct autoencoder
            // (same-s vs same-l) depends on the training base model, which is
            // only chosen on the Training page — offering it at commit time
            // meant guessing, and a wrong guess silently produced latents the
            // trainer discards ("falling back to live encoding"). The offer
            // lives on the Training page, next to the base-model picker.
            setNotice({
                severity: 'success',
                message: `Dataset created · ${data.clip_count} clips written to disk`,
            });
        } catch (e) { setError(extractError(e, 'Create Dataset failed')); }
    }

    function handleDiscard() {
        if (!project) return;
        setConfirm({
            title: 'Delete unsaved changes',
            body: `Delete all changes in “${project.name}” since the last created dataset? Audio files added since then will be removed.`,
            warning: 'This cannot be undone.',
            confirmLabel: 'Delete',
            busyLabel: 'Deleting…',
            danger: true,
            onConfirm: async () => {
                setError('');
                try {
                    const { data } = await api.post(`/api/projects/${encodeURIComponent(project.name)}/discard`);
                    setProject(data);
                    await refreshProjects();
                    setNotice({ severity: 'info', message: 'Unsaved changes discarded' });
                } catch (e) { setError(extractError(e, 'Delete failed')); }
            },
        });
    }

    async function handleOpenProjectFolder() {
        if (!project) return;
        try {
            await api.post(`/api/projects/${encodeURIComponent(project.name)}/open-folder`);
        } catch (e) { setError(extractError(e, 'Could not open the project folder')); }
    }

    function handleDeleteProject(name) {
        if (!name) return;
        setConfirm({
            title: 'Delete project',
            body: `Permanently delete project “${name}”? The project folder (audio copies/symlinks, sidecars, drafts) will be removed from disk. Original source files outside the project are never touched.`,
            warning: 'This cannot be undone.',
            confirmLabel: 'Delete',
            busyLabel: 'Deleting…',
            danger: true,
            onConfirm: async () => {
                setError('');
                try {
                    await api.delete(`/api/projects/${encodeURIComponent(name)}`);
                    if (selectedName === name) {
                        stopPlayback();
                        setSelectedName('');
                        setProject(null);
                        try { window.localStorage.removeItem('fragmenta.datasetPrep.lastProject'); } catch {}
                    }
                    await refreshProjects();
                } catch (e) { setError(extractError(e, 'Delete project failed')); }
            },
        });
    }

    async function handleChangeTemplatePreset(presetId) {
        if (!project) return;
        try {
            const { data } = await api.patch(
                `/api/projects/${encodeURIComponent(project.name)}/template`,
                { preset: presetId },
            );
            setProject(data);
        } catch (e) {
            setError(extractError(e, 'Could not update annotation style'));
        }
    }

    function handleClearSelectedAnnotations() {
        if (!project || selectedFiles.size === 0) return;
        const count = selectedFiles.size;
        const files = Array.from(selectedFiles);
        setConfirm({
            title: 'Clear',
            body: `Clear annotations on ${count} clip${count === 1 ? '' : 's'}? Buffered in memory until you Save or Create Dataset.`,
            warning: 'Use the Delete button to revert; this action itself can’t be undone in place.',
            confirmLabel: `Clear (${count})`,
            busyLabel: 'Clearing…',
            danger: true,
            onConfirm: async () => {
                setError('');
                try {
                    for (const f of files) {
                        await api.patch(
                            `/api/projects/${encodeURIComponent(project.name)}/clip/${encodeURIComponent(f)}`,
                            { prompt: '' },
                        );
                    }
                    clearSelection();
                    await refreshProject(project.name);
                } catch (e) { setError(extractError(e, 'Clear annotations failed')); }
            },
        });
    }

    async function handleInjectPrompts({ text, mode, scope }) {
        if (!project) return;
        // null = every clip in the project; the backend resolves it so we
        // never have to ship a few hundred file names up the wire.
        const files = scope === 'selected' ? Array.from(selectedFiles) : null;
        setError('');
        const { data } = await api.patch(
            `/api/projects/${encodeURIComponent(project.name)}/clips/prompt`,
            { text, files, mode },
        );
        await refreshProject(project.name);
        const n = data.updated;
        setNotice({
            severity: 'success',
            message: `Injected into ${n} clip${n === 1 ? '' : 's'} — buffered until you Save or Create Dataset.`,
        });
    }

    async function handleAnnotationsImported(data) {
        setAnnotationFile(null);
        if (project) await refreshProject(project.name);
        const n = data.updated;
        setNotice({
            severity: 'success',
            message: `Imported annotations for ${n} clip${n === 1 ? '' : 's'} — buffered until you Save or Create Dataset. Undo takes them back.`,
        });
    }

    async function handleUndoInject() {
        if (!project) return;
        setError('');
        const { data } = await api.post(
            `/api/projects/${encodeURIComponent(project.name)}/clips/prompt/undo`,
        );
        await refreshProject(project.name);
        const { restored, skipped } = data;
        setNotice({
            severity: skipped > 0 ? 'warning' : 'info',
            message: skipped > 0
                ? `Undid ${restored} clip${restored === 1 ? '' : 's'} — left ${skipped} you've edited since.`
                : `Undid the last inject on ${restored} clip${restored === 1 ? '' : 's'}.`,
        });
    }

    async function handleClipPromptChange(fileName, newPrompt) {
        if (!project) return;
        try {
            await api.patch(
                `/api/projects/${encodeURIComponent(project.name)}/clip/${encodeURIComponent(fileName)}`,
                { prompt: newPrompt },
            );
            // Reload to pick up dirty-state flip in the header.
            await refreshProject(project.name);
        } catch (e) { setError(extractError(e, 'Failed to save prompt')); }
    }

    function handleClipDelete(fileName) {
        if (!project) return;
        setConfirm({
            title: 'Remove clip',
            body: `Remove ${fileName} from this project? Only the project's copy (or symlink) is deleted — the original source file is never touched.`,
            warning: 'Immediate — this one cannot be discarded back.',
            confirmLabel: 'Remove',
            busyLabel: 'Removing…',
            danger: true,
            onConfirm: async () => {
                // Stop here rather than at the click, so cancelling the
                // dialog doesn't leave playback silenced for nothing.
                if (playingFile === fileName) stopPlayback();
                setError('');
                try {
                    await api.delete(
                        `/api/projects/${encodeURIComponent(project.name)}/clip/${encodeURIComponent(fileName)}`,
                    );
                    await refreshProject(project.name);
                } catch (e) { setError(extractError(e, 'Failed to delete clip')); }
            },
        });
    }

    // Two cards: the workbench header (title, load/new, errors) and, once a
    // project is open, the project itself.
    return (
        <Stack spacing={2}>
        <Paper variant="outlined" sx={{ p: { xs: 2.25, sm: 3 }, borderRadius: '24px' }}>
        <Stack spacing={2.5}>
            <Box>
                <Box sx={{ ...appStyles.sectionCardHeader, mb: 0.5 }}>
                    <Box component="span" sx={appStyles.sectionCardIcon}>
                        <Database size={20} />
                    </Box>
                    <Typography variant="h6" sx={appStyles.sectionCardTitle}>
                        Dataset Workbench
                    </Typography>
                    <Box sx={{ flex: 1 }} />
                    <Button
                        variant="outlined"
                        size="small"
                        startIcon={<FolderOpenIcon size={16} />}
                        onClick={() => setLoadOpen(true)}
                        disabled={projects.length === 0}
                    >
                        Load project
                    </Button>
                    <Button
                        variant="outlined"
                        size="small"
                        startIcon={<PlusIcon size={16} />}
                        onClick={() => setCreateOpen(true)}
                    >
                        New project
                    </Button>
                </Box>
                <Typography variant="body2" color="text.secondary">
                    Create a new dataset or load and edit one. 
                </Typography>
                <Typography variant="body2" color="text.secondary">
                     You can auto-annotate using Librosa and CLAP or annotate everything manually.
                </Typography>
            </Box>

            {error && (
                <Alert
                    severity={(errorCode === 'clap_not_available' || errorCode === 'clap_package_missing') ? 'warning' : 'error'}
                    onClose={() => { setError(''); setErrorCode(''); setErrorExtra(null); }}
                    action={
                        errorCode === 'clap_not_available' && onOpenCheckpointManager ? (
                            <Button
                                color="inherit"
                                size="small"
                                onClick={() => { setError(''); setErrorCode(''); setErrorExtra(null); onOpenCheckpointManager(); }}
                            >
                                Open Model Management
                            </Button>
                        ) : null
                    }
                >
                    <Box>
                        <Typography variant="body2">{error}</Typography>
                        {errorCode === 'clap_package_missing' && errorExtra?.install_command && (
                            <Box
                                component="pre"
                                sx={{
                                    mt: 1,
                                    mb: 0,
                                    p: 1,
                                    borderRadius: 1,
                                    bgcolor: 'action.hover',
                                    fontSize: '0.8rem',
                                    fontFamily: 'monospace',
                                    overflowX: 'auto',
                                }}
                            >
                                {errorExtra.install_command}
                            </Box>
                        )}
                    </Box>
                </Alert>
            )}
        </Stack>
        </Paper>

            {project && (
                <Paper variant="outlined" sx={{ p: { xs: 2.25, sm: 3 }, borderRadius: '24px' }}>
                <Stack spacing={2}>
                    <ProjectHeader
                        project={project}
                        onSave={handleSave}
                        onCommit={handleCommit}
                        onDiscard={handleDiscard}
                        onAddAudio={() => setIngestOpen(true)}
                        onOpenFolder={isDocker ? undefined : handleOpenProjectFolder}
                        onClose={handleCloseProject}
                        disabled={annotateBusy}
                    />

                    {annotateStarting && !isAnnotating && (
                        <Box>
                            <LinearProgress />
                            <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: 'block' }}>
                                {tier === 'rich'
                                    ? 'Starting annotation (the first run can take a while)…'
                                    : 'Starting annotation…'}
                            </Typography>
                        </Box>
                    )}

                    {isAnnotating && annotateJob && (
                        <Box>
                            {/* Same motion as pre-encode: slides until the first
                                clip is done, then fills with dashes running ahead. */}
                            <LinearProgress
                                variant={annotateJob.total > 0 && annotateJob.current > 0 ? 'buffer' : 'indeterminate'}
                                value={annotateJob.total > 0 ? (annotateJob.current / annotateJob.total) * 100 : undefined}
                                valueBuffer={annotateJob.total > 0
                                    ? (Math.min(annotateJob.current + 1, annotateJob.total) / annotateJob.total) * 100
                                    : undefined}
                            />
                            <Box sx={{ mt: 0.75, display: 'flex', alignItems: 'center', gap: 1.5 }}>
                                <Typography variant="caption" color="text.secondary" sx={{ flex: 1 }}>
                                    Annotating {annotateJob.current} / {annotateJob.total}
                                    {annotateJob.current_file ? ` · ${annotateJob.current_file}` : ''}
                                </Typography>
                                <Button
                                    size="small"
                                    variant="outlined"
                                    color="error"
                                    startIcon={<StopIcon size={14} />}
                                    onClick={handleCancelAnnotate}
                                >
                                    Stop
                                </Button>
                            </Box>
                        </Box>
                    )}

                    {isPreEncoding && preEncodeJob && (
                        <PreEncodeProgress job={preEncodeJob} onStop={handleCancelPreEncode} />
                    )}

                    {/* Two columns: the clip table gets the page, the tools get
                        a rail. Below lg the rail can't hold its width, so it
                        stacks under the table rather than squeezing the
                        annotation column. */}
                    <Box
                        sx={{
                            display: 'flex',
                            flexDirection: { xs: 'column', lg: 'row' },
                            alignItems: 'flex-start',
                            gap: 2,
                        }}
                    >
                        <Box sx={{ flex: 1, minWidth: 0, width: '100%' }}>
                            <ClipTable
                                projectName={selectedName}
                                clips={project.clips}
                                playingFile={playingFile}
                                playProgress={playProgress}
                                onPlayToggle={handlePlayToggle}
                                onSeek={handleSeek}
                                onPromptChange={handleClipPromptChange}
                                onAnnotate={(fname) => handleAnnotate([fname], { skip_existing: false })}
                                onDelete={handleClipDelete}
                                onSlice={(fname) => {
                                    if (playingFile === fname) stopPlayback();
                                    setSliceTarget(fname);
                                }}
                                selectedFiles={selectedFiles}
                                onToggleSelected={toggleSelected}
                                onToggleSelectAll={() => toggleSelectAll(project.clips)}
                                disabled={annotateBusy}
                            />
                        </Box>

                        <Box
                            sx={{
                                // 300 px of cards plus 20 px each side, so the
                                // scroll area doesn't clip the cards' shadows.
                                width: { xs: '100%', lg: 340 },
                                p: { lg: '20px' },
                                m: { lg: '-20px' },
                                flex: 'none',
                                display: 'flex',
                                flexDirection: 'column',
                                gap: 2,
                                // Sticky so the tools stay reachable while a
                                // few hundred clips scroll past; capped to the
                                // window and scrollable on its own, or its lower
                                // sections (an open vocabulary) can't be reached.
                                position: { lg: 'sticky' },
                                top: { lg: -4 },
                                maxHeight: { lg: 'calc(100vh + 8px)' },
                                overflowY: { lg: 'auto' },
                            }}
                        >
                            <InspectorRail
                                project={project}
                                health={health}
                                tier={tier}
                                skipExisting={skipExisting}
                                annotateBusy={annotateBusy}
                                annotateStarting={annotateStarting}
                                selectedFiles={selectedFiles}
                                onChangeTier={changeTier}
                                onChangeSkip={setSkipExisting}
                                onChangePreset={handleChangeTemplatePreset}
                                onAnnotateAll={() => handleAnnotate('all')}
                                onClearSelected={handleClearSelectedAnnotations}
                                onSelectFiles={(files) => setSelectedFiles(new Set(files))}
                                onDeselect={clearSelection}
                                onInject={handleInjectPrompts}
                                onUndoInject={handleUndoInject}
                                onImportAnnotations={setAnnotationFile}
                                onError={(msg) => setError(msg)}
                                requestConfirm={setConfirm}
                            />
                        </Box>
                    </Box>

                    <audio
                        ref={audioRef}
                        style={{ display: 'none' }}
                        onLoadedMetadata={(e) => {
                            // A waveform click that landed before the file was
                            // loaded parks the offset in pendingSeekRef; now
                            // that duration is known, honour it.
                            const a = e.currentTarget;
                            const pending = pendingSeekRef.current;
                            pendingSeekRef.current = null;
                            if (pending == null || !a.duration || !isFinite(a.duration)) return;
                            a.currentTime = Math.min(pending * a.duration, Math.max(0, a.duration - 0.05));
                        }}
                        onTimeUpdate={(e) => {
                            const a = e.currentTarget;
                            if (a.duration && isFinite(a.duration)) {
                                setPlayProgress(a.currentTime / a.duration);
                            }
                        }}
                        onEnded={() => { pendingSeekRef.current = null; setPlayingFile(null); setPlayProgress(0); }}
                        onError={(e) => {
                            const a = e.currentTarget;
                            const file = loadedFileRef.current;
                            // The web engine can't play this format (FLAC on
                            // macOS): retry once with the backend's WAV copy.
                            if (file && !a.src.includes('format=wav')) {
                                a.src = `${a.src}?format=wav`;
                                setPlayingFile(file);
                                playingFileRef.current = file;
                                a.play().catch((err) => {
                                    if (!isHandledPlayError(err)) setPlayingFile(null);
                                });
                                return;
                            }
                            pendingSeekRef.current = null;
                            setPlayingFile(null);
                            setPlayProgress(0);
                            if (file) setError(`Couldn't play ${file}.`);
                        }}
                    />
                </Stack>
                </Paper>
            )}

            <CreateProjectDialog
                open={createOpen}
                existingNames={projects.map((p) => p.name)}
                onClose={() => setCreateOpen(false)}
                onCreated={async (name) => {
                    setCreateOpen(false);
                    await refreshProjects();
                    setSelectedName(name);
                }}
            />

            <LoadProjectDialog
                open={loadOpen}
                projects={projects}
                currentName={selectedName}
                onClose={() => setLoadOpen(false)}
                onLoad={(name) => {
                    setLoadOpen(false);
                    trySelectProject(name);
                }}
                onDeleteProject={handleDeleteProject}
            />

            <AnnotationImportDialog
                file={annotationFile}
                projectName={project?.name}
                onClose={() => setAnnotationFile(null)}
                onImported={handleAnnotationsImported}
            />

            <IngestDialog
                open={ingestOpen}
                projectName={project?.name}
                isDocker={isDocker}
                onClose={() => setIngestOpen(false)}
                onIngested={async () => {
                    setIngestOpen(false);
                    if (project) await refreshProject(project.name);
                    await refreshProjects();
                }}
            />

            <SliceDialog
                open={Boolean(sliceTarget)}
                projectName={project?.name}
                fileName={sliceTarget}
                onClose={() => setSliceTarget(null)}
                onSliced={async () => {
                    clearSelection();
                    if (project) await refreshProject(project.name);
                    await refreshProjects();
                }}
            />

            <Dialog
                open={Boolean(confirm)}
                onClose={confirmBusy ? undefined : () => setConfirm(null)}
                aria-labelledby="dataset-confirm-title"
            >
                <DialogTitle id="dataset-confirm-title">
                    {confirm?.title}
                </DialogTitle>
                <DialogContent>
                    <Typography sx={appStyles.dialogBodyText}>
                        {confirm?.body}
                    </Typography>
                    {confirm?.warning && (
                        <Typography variant="body2" color="warning.main" sx={appStyles.dialogErrorText}>
                            {confirm.warning}
                        </Typography>
                    )}
                </DialogContent>
                <DialogActions>
                    <Button onClick={() => setConfirm(null)} disabled={confirmBusy}>
                        Cancel
                    </Button>
                    <Button
                        onClick={async () => {
                            if (!confirm?.onConfirm) { setConfirm(null); return; }
                            setConfirmBusy(true);
                            try {
                                await confirm.onConfirm();
                            } finally {
                                setConfirmBusy(false);
                                setConfirm(null);
                            }
                        }}
                        color={confirm?.danger ? 'error' : 'primary'}
                        variant="contained"
                        disabled={confirmBusy}
                    >
                        {confirmBusy ? (confirm?.busyLabel || 'Working…') : (confirm?.confirmLabel || 'Confirm')}
                    </Button>
                </DialogActions>
            </Dialog>


            <Portal>
                <Snackbar
                    open={Boolean(notice)}
                    autoHideDuration={4000}
                    onClose={() => setNotice(null)}
                    anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
                >
                    {notice ? (
                        <Alert
                            onClose={() => setNotice(null)}
                            severity={notice.severity}
                            variant="filled"
                            sx={{ width: '100%' }}
                        >
                            {notice.message}
                        </Alert>
                    ) : undefined}
                </Snackbar>
            </Portal>
        </Stack>
    );
}

// ---------- subcomponents --------------------------------------------------

const INJECT_MODES = [
    { id: 'append', label: 'Append', hint: 'after the existing text' },
    { id: 'prepend', label: 'Prepend', hint: 'before the existing text' },
    { id: 'replace', label: 'Replace', hint: 'discard the existing text' },
];

/**
 * Bulk annotation injection — one line of text spliced into many clips at
 * once. Sits under the auto-annotate toolbar and only shows once clips are
 * in the project.
 *
 * Append is the default because injecting is a repeatable act: you add
 * "recorded at 120bpm", then "analog synth", then a mic note, and each pass
 * has to survive the last. Replace is there when you mean it.
 *
 * Scope follows the table selection — selecting rows is an explicit act of
 * intent, so it would be wrong to keep aiming at all clips afterwards. The
 * button always spells out the exact count it will touch, so the target is
 * never a guess.
 */
function PromptInjector({ clipCount, selectedCount, undoDepth, onInject, onUndo, onError, disabled, vertical = false }) {
    const [text, setText] = useState('');
    const [mode, setMode] = useState('append');
    const [scope, setScope] = useState('all');
    const [busy, setBusy] = useState(false);
    const [undoing, setUndoing] = useState(false);

    const hasSelection = selectedCount > 0;
    useEffect(() => { setScope(hasSelection ? 'selected' : 'all'); }, [hasSelection]);

    const targetCount = scope === 'selected' ? selectedCount : clipCount;
    const trimmed = text.trim();
    const busyAny = busy || undoing;
    const canInject = trimmed.length > 0 && targetCount > 0 && !disabled && !busyAny;
    const canUndo = undoDepth > 0 && !disabled && !busyAny;

    const submit = async () => {
        if (!canInject) return;
        setBusy(true);
        try {
            await onInject({ text: trimmed, mode, scope });
            setText('');
        } catch (e) {
            onError(extractError(e, 'Inject failed'));
        } finally {
            setBusy(false);
        }
    };

    const undo = async () => {
        if (!canUndo) return;
        setUndoing(true);
        try {
            await onUndo();
        } catch (e) {
            onError(extractError(e, 'Undo failed'));
        } finally {
            setUndoing(false);
        }
    };

    return (
        <Box sx={vertical
            ? { display: 'flex', flexDirection: 'column', gap: 1.25 }
            : { display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 1 }}
        >
            <Tooltip title={TIPS.dataset.injectText}>
                <TextField
                    size="small"
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    // Enter is the natural gesture for a one-line field, and
                    // this one gets used over and over.
                    onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); submit(); } }}
                    placeholder={vertical ? 'Text to inject…' : 'Text to inject into annotations…'}
                    disabled={disabled}
                    multiline={vertical}
                    maxRows={vertical ? 4 : undefined}
                    sx={vertical ? { width: '100%' } : { flex: 1, minWidth: 220 }}
                    InputProps={{
                        startAdornment: (
                            <Box sx={{ display: 'flex', mr: 1, color: 'text.disabled' }}>
                                <TextCursorInput size={15} />
                            </Box>
                        ),
                    }}
                />
            </Tooltip>

            <Box sx={vertical
                ? { display: 'flex', gap: 1, '& > *': { flex: 1, minWidth: 0 } }
                : { display: 'contents' }}
            >
            <Tooltip title={TIPS.dataset.injectMode}>
                <FormControl size="small" sx={vertical ? {} : { minWidth: 116 }}>
                    <Select
                        value={mode}
                        onChange={(e) => setMode(e.target.value)}
                        disabled={disabled}
                        renderValue={(v) => (INJECT_MODES.find((m) => m.id === v) || {}).label || v}
                    >
                        {INJECT_MODES.map((m) => (
                            <MenuItem key={m.id} value={m.id}>
                                <Box>
                                    <Typography variant="body2">{m.label}</Typography>
                                    <Typography variant="caption" color="text.secondary">
                                        {m.hint}
                                    </Typography>
                                </Box>
                            </MenuItem>
                        ))}
                    </Select>
                </FormControl>
            </Tooltip>

            <Tooltip title={TIPS.dataset.injectScope}>
                <FormControl size="small" sx={vertical ? {} : { minWidth: 132 }}>
                    <Select
                        value={scope}
                        onChange={(e) => setScope(e.target.value)}
                        disabled={disabled}
                    >
                        <MenuItem value="all">All clips ({clipCount})</MenuItem>
                        <MenuItem value="selected" disabled={!hasSelection}>
                            Selected ({selectedCount})
                        </MenuItem>
                    </Select>
                </FormControl>
            </Tooltip>
            </Box>

            <Box sx={vertical
                ? { display: 'flex', gap: 1, '& > *': { flex: 1, minWidth: 0 } }
                : { display: 'contents' }}
            >
            <Button
                variant="contained"
                size="small"
                startIcon={busy
                    ? <CircularProgress size={16} color="inherit" />
                    : <PlusIcon size={16} />}
                onClick={submit}
                disabled={!canInject}
            >
                {busy ? 'Injecting…' : `Inject into ${targetCount}`}
            </Button>

            {/* Only present once there's something to undo — an always-on
                dead button next to a live one reads as broken. */}
            {undoDepth > 0 && (
                <Tooltip title={TIPS.dataset.injectUndo}>
                    <span style={vertical ? { display: 'flex' } : undefined}>
                        <Button
                            variant="outlined"
                            size="small"
                            fullWidth={vertical}
                            startIcon={undoing
                                ? <CircularProgress size={16} color="inherit" />
                                : <Undo2 size={16} />}
                            onClick={undo}
                            disabled={!canUndo}
                        >
                            {undoing ? 'Undoing…' : 'Undo'}
                        </Button>
                    </span>
                </Tooltip>
            )}
            </Box>
        </Box>
    );
}

/**
 * Inspector rail — every annotation tool, docked to the right of the clip
 * table instead of stacked above it.
 *
 * The point is that tools grow sideways rather than pushing the data down the
 * page: the table now starts at the top of its own card, and adding a tool
 * later means adding a band here rather than another full-width toolbar row.
 * Each band also owns its own settings, so configuration sits inside the tool
 * it configures instead of beside the button that runs it.
 */
function InspectorRail({
    project,
    health,
    tier,
    skipExisting,
    annotateBusy,
    annotateStarting,
    selectedFiles,
    onChangeTier,
    onChangeSkip,
    onChangePreset,
    onAnnotateAll,
    onClearSelected,
    onSelectFiles,
    onDeselect,
    onInject,
    onUndoInject,
    onImportAnnotations,
    onError,
    requestConfirm,
}) {
    const importInputRef = useRef(null);
    const selectedCount = selectedFiles.size;
    const clipCount = project.clips.length;

    return (
        <>
            <RailSection title="Auto-annotate" icon={<WandSparkles size={15} />}>
                <Tooltip title={TIPS.dataset.templatePreset}>
                    <FormControl size="small" fullWidth>
                        <Select
                            value={project.prompt_template_preset || 'music'}
                            onChange={(e) => onChangePreset(e.target.value)}
                            disabled={annotateBusy}
                            renderValue={(v) => {
                                const p = (project.prompt_template_presets || []).find((x) => x.id === v);
                                return p ? p.label : v;
                            }}
                        >
                            {(project.prompt_template_presets || []).map((p) => (
                                <MenuItem key={p.id} value={p.id}>
                                    <Box>
                                        <Typography variant="body2">{p.label}</Typography>
                                        <Typography variant="caption" color="text.secondary">
                                            {p.description}
                                        </Typography>
                                    </Box>
                                </MenuItem>
                            ))}
                        </Select>
                    </FormControl>
                </Tooltip>

                <Tooltip title={TIPS.dataset.richAnnotate}>
                    <FormControlLabel
                        control={
                            <Switch
                                size="small"
                                checked={tier === 'rich'}
                                onChange={(e) => onChangeTier(e.target.checked ? 'rich' : 'basic')}
                                disabled={annotateBusy}
                            />
                        }
                        label={<Typography variant="caption" color="text.secondary">Rich annotation</Typography>}
                        sx={{ mr: 0 }}
                    />
                </Tooltip>

                <Tooltip title={TIPS.dataset.skipAnnotated}>
                    <FormControlLabel
                        control={
                            <Switch
                                size="small"
                                checked={skipExisting}
                                onChange={(e) => onChangeSkip(e.target.checked)}
                                disabled={annotateBusy}
                            />
                        }
                        label={<Typography variant="caption" color="text.secondary">Skip already annotated</Typography>}
                        sx={{ mr: 0 }}
                    />
                </Tooltip>

                <Tooltip title={TIPS.dataset.autoAnnotateAll}>
                    {/* span — keeps the tooltip alive while the button is disabled */}
                    <span style={{ display: 'flex' }}>
                        <Button
                            variant="contained"
                            color="warm"
                            size="medium"
                            fullWidth
                            startIcon={annotateStarting
                                ? <CircularProgress size={16} color="inherit" />
                                : <WandSparkles size={16} />}
                            onClick={onAnnotateAll}
                            disabled={annotateBusy || project.clip_count === 0}
                        >
                            {annotateStarting ? 'Starting…' : `Auto-annotate all ${clipCount}`}
                        </Button>
                    </span>
                </Tooltip>
                {/* The vocabulary only feeds the Rich tier, so its button
                    lives in the band that switched it on. */}
                {tier === 'rich' && (
                    <ClapVocabButton disabled={annotateBusy} requestConfirm={requestConfirm} />
                )}
            </RailSection>


            <RailSection title="Import annotations" icon={<FileTextIcon size={15} />}>
                <Tooltip title={TIPS.dataset.importAnnotations}>
                    <span style={{ display: 'flex' }}>
                        <input
                            ref={importInputRef}
                            type="file"
                            accept={ANNOTATION_FILE_TYPES}
                            style={{ display: 'none' }}
                            onChange={(e) => {
                                const picked = e.target.files && e.target.files[0];
                                e.target.value = '';
                                if (picked) onImportAnnotations(picked);
                            }}
                        />
                        <Button
                            variant="outlined"
                            size="medium"
                            fullWidth
                            startIcon={<FileTextIcon size={16} />}
                            onClick={() => importInputRef.current && importInputRef.current.click()}
                            disabled={annotateBusy || clipCount === 0}
                        >
                            Choose a file…
                        </Button>
                    </span>
                </Tooltip>
            </RailSection>

            <RailSection title="Inject text" icon={<TextCursorInput size={15} />}>
                <PromptInjector
                    vertical
                    clipCount={clipCount}
                    selectedCount={selectedCount}
                    undoDepth={project.inject_undo_depth || 0}
                    onInject={onInject}
                    onUndo={onUndoInject}
                    onError={onError}
                    disabled={annotateBusy}
                />
            </RailSection>

            <HealthSection health={health} onSelectFiles={onSelectFiles} />

            {/* Last, and only while something is ticked — a destructive verb
                shouldn't sit between the tools you reach for constantly, and
                the rail shouldn't carry a band whose every control is dead. */}
            {selectedCount > 0 && (
                <RailSection
                    title="Selection"
                    icon={<MusicIcon size={15} />}
                    badge={
                        <Typography variant="caption" color="primary.main">
                            {selectedCount}
                        </Typography>
                    }
                >
                    <Button
                        variant="outlined"
                        color="error"
                        size="small"
                        fullWidth
                        startIcon={<TrashIcon size={16} />}
                        onClick={onClearSelected}
                        disabled={annotateBusy}
                    >
                        Clear annotations ({selectedCount})
                    </Button>
                    <Button size="small" fullWidth onClick={onDeselect} disabled={annotateBusy}>
                        Deselect all
                    </Button>
                </RailSection>
            )}
        </>
    );
}

// `requestConfirm` is the parent's setConfirm — the confirm dialog lives at
// the DatasetPrep level, so destructive actions down here route back up to
// it rather than falling back to a browser-native prompt.
function ClapVocabButton({ disabled, requestConfirm }) {
    const [labels, setLabels] = useState({ genre: [], mood: [], instruments: [] });
    const [overridden, setOverridden] = useState(false);
    const [dirty, setDirty] = useState(false);
    const [busy, setBusy] = useState(false);
    const [vocabError, setVocabError] = useState('');

    const [open, setOpen] = useState(false);

    const load = useCallback(async () => {
        try {
            const { data } = await api.get('/api/annotator-labels');
            setLabels(data.labels || { genre: [], mood: [], instruments: [] });
            setOverridden(!!data.overridden);
            setDirty(false);
            setVocabError('');
        } catch (e) {
            setVocabError(extractError(e, 'Failed to load vocabulary'));
        }
    }, []);
    useEffect(() => { load(); }, [load]);

    function setCategory(cat, values) {
        setLabels((prev) => ({ ...prev, [cat]: values }));
        setDirty(true);
    }

    async function save() {
        setBusy(true);
        setVocabError('');
        try {
            await api.put('/api/annotator-labels', labels);
            setDirty(false);
            setOverridden(true);
            setOpen(false);
        } catch (e) {
            setVocabError(extractError(e, 'Failed to save vocabulary'));
        } finally {
            setBusy(false);
        }
    }

    function reset() {
        requestConfirm({
            title: 'Reset vocabulary',
            body: 'Reset the annotation vocabulary to the built-in defaults?',
            warning: 'Your custom tags will be lost.',
            confirmLabel: 'Reset',
            busyLabel: 'Resetting…',
            danger: true,
            onConfirm: async () => {
                setBusy(true);
                setVocabError('');
                try {
                    await api.delete('/api/annotator-labels');
                    const { data } = await api.get('/api/annotator-labels');
                    setLabels(data.labels || { genre: [], mood: [], instruments: [] });
                    setOverridden(false);
                    setDirty(false);
                } catch (e) {
                    setVocabError(extractError(e, 'Failed to reset vocabulary'));
                } finally {
                    setBusy(false);
                }
            },
        });
    }

    // A button in the rail; the editing happens in a dialog (tag lists are far
    // too tall for the rail). Cancel discards unsaved edits.
    const cancel = () => { if (dirty) load(); setOpen(false); };
    return (
        <>
            <Button
                variant="outlined"
                fullWidth
                startIcon={<TagsIcon size={16} />}
                onClick={() => setOpen(true)}
                disabled={disabled}
            >
                Edit CLAP vocabulary
            </Button>
            <Dialog open={open} onClose={cancel} maxWidth="sm" fullWidth>
                <DialogTitle>CLAP vocabulary</DialogTitle>
                <DialogContent>
                    <Stack spacing={2}>
                        <Typography variant="body2" color="text.secondary">
                            Words CLAP scores each clip against. Empty categories are ignored. Tweak to match your dataset's territory.
                        </Typography>
                        <VocabCategory
                            label="Genre"
                            values={labels.genre || []}
                            onChange={(v) => setCategory('genre', v)}
                            disabled={disabled || busy}
                        />
                        <VocabCategory
                            label="Mood"
                            values={labels.mood || []}
                            onChange={(v) => setCategory('mood', v)}
                            disabled={disabled || busy}
                        />
                        <VocabCategory
                            label="Instruments"
                            values={labels.instruments || []}
                            onChange={(v) => setCategory('instruments', v)}
                            disabled={disabled || busy}
                        />
                        {vocabError && <Alert severity="error" onClose={() => setVocabError('')}>{vocabError}</Alert>}
                    </Stack>
                </DialogContent>
                <DialogActions>
                    <Button variant="text" onClick={reset} disabled={busy || !overridden}>
                        Reset to defaults
                    </Button>
                    <Box sx={{ flex: 1 }} />
                    <Button variant="outlined" onClick={cancel} disabled={busy}>Cancel</Button>
                    <Button variant="contained" onClick={save} disabled={busy || !dirty}>Save</Button>
                </DialogActions>
            </Dialog>
        </>
    );
}

function VocabCategory({ label, values, onChange, disabled }) {
    return (
        <Autocomplete
            multiple
            freeSolo
            options={[]}
            value={values}
            onChange={(_e, newValues) => onChange(newValues)}
            disabled={disabled}
            renderTags={(value, getTagProps) =>
                value.map((option, index) => {
                    const tagProps = getTagProps({ index });
                    return (
                        <Chip
                            variant="outlined"
                            size="small"
                            label={option}
                            {...tagProps}
                            key={`${option}-${index}`}
                        />
                    );
                })
            }
            renderInput={(params) => (
                <TextField
                    {...params}
                    label={label}
                    placeholder="Add tag, press Enter"
                    size="small"
                    // Wraps onto several lines: the 24 px of taller elements,
                    // not the one-line pill.
                    sx={{ '& .MuiOutlinedInput-root': { borderRadius: '24px' } }}
                />
            )}
        />
    );
}

function LoadProjectDialog({ open, projects, currentName, onClose, onLoad, onDeleteProject }) {
    const [picked, setPicked] = useState(currentName || '');

    useEffect(() => {
        if (open) setPicked(currentName || (projects[0]?.name ?? ''));
    }, [open, currentName, projects]);

    return (
        <Dialog open={open} onClose={onClose} maxWidth="sm" fullWidth>
            <DialogTitle>Load project</DialogTitle>
            <DialogContent>
                {projects.length === 0 ? (
                    <Typography variant="body2" color="text.secondary" sx={{ py: 2 }}>
                        No projects yet. Create one first.
                    </Typography>
                ) : (
                    <RadioGroup value={picked} onChange={(e) => setPicked(e.target.value)}>
                        {projects.map((p) => (
                            <Box
                                key={p.name}
                                sx={{ display: 'flex', alignItems: 'center', gap: 1, py: 0.25 }}
                            >
                                <FormControlLabel
                                    value={p.name}
                                    control={<Radio size="small" />}
                                    label={
                                        <Box>
                                            <Typography variant="body2">{p.name}</Typography>
                                            <Typography variant="caption" color="text.secondary">
                                                {p.clip_count} clip{p.clip_count === 1 ? '' : 's'}
                                                {p.has_draft ? ' · has unsaved draft' : ''}
                                            </Typography>
                                        </Box>
                                    }
                                    sx={{ alignItems: 'flex-start', flex: 1, mr: 0 }}
                                />
                                <Tooltip title={TIPS.dataset.deleteProject}>
                                    <span>
                                        <IconButton
                                            size="small"
                                            sx={{ color: 'text.disabled', '&:hover': { color: 'error.main', bgcolor: 'action.hover' } }}
                                            onClick={() => onDeleteProject(p.name)}
                                        >
                                            <TrashIcon size={16} />
                                        </IconButton>
                                    </span>
                                </Tooltip>
                            </Box>
                        ))}
                    </RadioGroup>
                )}
            </DialogContent>
            <DialogActions>
                <Button onClick={onClose}>Cancel</Button>
                <Button
                    variant="contained"
                    onClick={() => onLoad(picked)}
                    disabled={!picked || projects.length === 0}
                >
                    Load
                </Button>
            </DialogActions>
        </Dialog>
    );
}

function ProjectHeader({ project, onSave, onCommit, onDiscard, onAddAudio, onOpenFolder, onClose, disabled }) {
    const stateLabel = (() => {
        if (project.dirty && project.has_unsaved_changes) return 'Unsaved changes';
        if (project.dirty && !project.has_unsaved_changes) return 'Draft saved · dataset not created';
        if (!project.dirty) return 'Dataset created';
        return '';
    })();
    return (
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, flexWrap: 'wrap' }}>
            <Stack direction="row" spacing={2} alignItems="center" sx={{ flex: 1, minWidth: 240 }}>
                <Box>
                    {/* overline / h5: the page normalises body/caption sizes, so
                        these use variants it leaves alone. */}
                    <Typography component="div" variant="overline" sx={datasetStyles.kicker}>Project</Typography>
                    <Typography component="h2" variant="h5" sx={datasetStyles.projectName}>{project.name}</Typography>
                    <Typography variant="body2" color="text.secondary">
                        {project.clip_count} clip{project.clip_count === 1 ? '' : 's'}
                        {' · '}{stateLabel}
                    </Typography>
                </Box>
            </Stack>
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                <Button
                    variant="outlined"
                    size="small"
                    startIcon={<MusicIcon size={16} />}
                    onClick={onAddAudio}
                    disabled={disabled}
                >
                    Add audio
                </Button>
                {onOpenFolder && (
                    <Tooltip title={TIPS.dataset.openOnDisk}>
                        <Button
                            variant="outlined"
                            size="small"
                            startIcon={<FolderOpenIcon size={16} />}
                            onClick={onOpenFolder}
                        >
                            Open on disk
                        </Button>
                    </Tooltip>
                )}
                <Tooltip title={TIPS.dataset.discardChanges}>
                    <span>
                        <Button
                            variant="outlined"
                            color="error"
                            size="small"
                            startIcon={<TrashIcon size={16} />}
                            onClick={onDiscard}
                            disabled={disabled || !project.dirty}
                        >
                            Delete
                        </Button>
                    </span>
                </Tooltip>
                <Tooltip title={TIPS.dataset.saveDraft}>
                    <span>
                        <Button
                            variant="outlined"
                            size="small"
                            startIcon={<SaveIcon size={16} />}
                            onClick={onSave}
                            disabled={disabled || !project.has_unsaved_changes}
                        >
                            Save
                        </Button>
                    </span>
                </Tooltip>
                <Tooltip title={TIPS.dataset.createDataset}>
                    <span>
                        <Button
                            variant="contained"
                            color="success"
                            size="small"
                            startIcon={<DatasetIcon size={16} />}
                            onClick={onCommit}
                            disabled={disabled || !project.dirty}
                        >
                            Create dataset
                        </Button>
                    </span>
                </Tooltip>
                <Tooltip title={TIPS.dataset.closeProject}>
                    <Button
                        variant="outlined"
                        size="small"
                        startIcon={<CloseIcon size={16} />}
                        onClick={onClose}
                    >
                        Close
                    </Button>
                </Tooltip>
            </Stack>
        </Box>
    );
}

/**
 * One collapsible band in the inspector rail. Kept deliberately lighter than
 * MUI's Accordion — the rail holds several of these and the Accordion's own
 * padding and dividers stack up into exactly the bulk the rail exists to
 * avoid.
 */
function RailSection({ title, icon, defaultOpen = true, badge, children }) {
    const [open, setOpen] = useState(defaultOpen);
    return (
        <Box sx={datasetStyles.railCard}>
            <ButtonBase
                onClick={() => setOpen((o) => !o)}
                aria-expanded={open}
                sx={datasetStyles.railHeader}
            >
                <Typography component="h3" variant="subtitle1" sx={datasetStyles.railTitle}>
                    {title}
                </Typography>
                {badge}
                <Box
                    component="span"
                    sx={{
                        display: 'flex',
                        color: 'text.disabled',
                        transform: open ? 'rotate(180deg)' : 'none',
                        transition: 'transform .18s',
                    }}
                >
                    <ChevronDownIcon size={15} />
                </Box>
            </ButtonBase>
            <Collapse in={open} unmountOnExit>
                <Stack spacing={1.5} sx={{ px: 2.25, pb: 2.25, pt: 0.25 }}>
                    {children}
                </Stack>
            </Collapse>
        </Box>
    );
}

/**
 * Health as rail content rather than a full-width card: a status line plus the
 * chips, each of which selects the clips it counts. Returns null when there's
 * nothing loaded yet so the rail doesn't show an empty band.
 */
function HealthSection({ health, onSelectFiles }) {
    if (!health || health.total_clips === 0) return null;
    const empty = health.empty_prompts || { count: 0, files: [] };
    const tooShort = health.too_short || { count: 0, files: [] };
    const dups = health.duplicate_annotations || { count: 0, group_count: 0, files: [] };
    const unsupported = health.unsupported_format || { count: 0, accepted: [], files: [] };
    const issues = empty.count + tooShort.count
        + dups.count + unsupported.count;

    // Three-tier status driven by the share of unique clips touched by any
    // health check. A single file showing up in multiple categories only
    // counts once.
    const affected = new Set([
        ...empty.files,
        ...tooShort.files,
        ...dups.files,
        ...unsupported.files,
    ]);
    const affectedRatio = health.total_clips > 0 ? affected.size / health.total_clips : 0;
    let status;
    if (affected.size === 0) status = 'ok';
    else if (affectedRatio > 0.5) status = 'bad';
    else status = 'warn';

    const statusColor = (
        status === 'ok' ? 'success.main'
        : status === 'warn' ? 'warm.main'
        : 'error.main'
    );
    const statusText = (
        status === 'ok'
            ? `All clean · ${health.total_clips} clip${health.total_clips === 1 ? '' : 's'} ready`
            : `${affected.size} of ${health.total_clips} clip${health.total_clips === 1 ? '' : 's'} flagged`
    );

    return (
        <RailSection
            title="Health"
            icon={<HealthIcon size={15} />}
            badge={
                <Box
                    sx={{
                        width: 8,
                        height: 8,
                        borderRadius: '50%',
                        bgcolor: statusColor,
                        // Soft halo so the dot reads as a status indicator,
                        // not stray decoration.
                        boxShadow: (theme) =>
                            `0 0 0 3px ${theme.palette.mode === 'dark' ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)'}`,
                    }}
                />
            }
        >
            <Typography variant="caption" sx={{ color: statusColor }}>
                {statusText}
            </Typography>

            {issues > 0 && (
                <Box
                    sx={{
                        display: 'flex',
                        alignItems: 'flex-start',
                        gap: 0.75,
                        flexWrap: 'wrap',
                    }}
                >
                    {empty.count > 0 && (
                        <Tooltip title={TIPS.dataset.emptyPrompts}>
                            <Chip
                                size="small"
                                variant="outlined"
                                color="warning"
                                label={`${empty.count} empty annotation${empty.count === 1 ? '' : 's'}`}
                                onClick={() => onSelectFiles(empty.files)}
                            />
                        </Tooltip>
                    )}
                    {tooShort.count > 0 && (
                        <Tooltip title={TIPS.dataset.tooShort(tooShort.threshold_sec)}>
                            <Chip
                                size="small"
                                variant="outlined"
                                color="error"
                                label={`${tooShort.count} too short (< ${tooShort.threshold_sec}s)`}
                                onClick={() => onSelectFiles(tooShort.files)}
                            />
                        </Tooltip>
                    )}
                    {dups.count > 0 && (
                        <Tooltip title={TIPS.dataset.duplicates(dups.group_count)}>
                            <Chip
                                size="small"
                                variant="outlined"
                                color="warning"
                                label={`${dups.count} duplicate annotation${dups.count === 1 ? '' : 's'}`}
                                onClick={() => onSelectFiles(dups.files)}
                            />
                        </Tooltip>
                    )}
                    {unsupported.count > 0 && (
                        <Tooltip title={TIPS.dataset.unsupported(unsupported.accepted)}>
                            <Chip
                                size="small"
                                variant="outlined"
                                color="error"
                                label={`${unsupported.count} unsupported format${unsupported.count === 1 ? '' : 's'}`}
                                onClick={() => onSelectFiles(unsupported.files)}
                            />
                        </Tooltip>
                    )}
                </Box>
            )}
        </RailSection>
    );
}

const PEAKS_FETCH_DELAY_MS = 150;

function Waveform({ projectName, fileName, isActive, progress, onSeek, colorIndex = 0 }) {
    const canvasRef = useRef(null);
    const theme = useTheme();
    const [peaks, setPeaks] = useState(null);
    const [failed, setFailed] = useState(false);
    const scrubbingRef = useRef(false);

    useEffect(() => {
        let cancelled = false;
        setPeaks(null);
        setFailed(false);
        if (!projectName || !fileName) return;
        const url = `/api/projects/${encodeURIComponent(projectName)}/clip/${encodeURIComponent(fileName)}/peaks?n=400`;
        // A short wait: a row that only passes through on a fast scroll is
        // gone again before the server is asked to decode its file.
        const timer = setTimeout(() => {
            api.get(url)
                .then(({ data }) => { if (!cancelled) setPeaks(data?.peaks || []); })
                .catch(() => { if (!cancelled) setFailed(true); });
        }, PEAKS_FETCH_DELAY_MS);
        return () => { cancelled = true; clearTimeout(timer); };
    }, [projectName, fileName]);

    // The cell's width follows the window, so redraw when it changes.
    const [width, setWidth] = useState(0);
    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return undefined;
        const ro = new ResizeObserver(() => setWidth(canvas.clientWidth));
        ro.observe(canvas);
        return () => ro.disconnect();
    }, []);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (!(w > 0 && h > 0)) return;
        if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
        if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        const { main: deep, faint } = waveColor(theme, colorIndex);
        if (!peaks || !peaks.length) {
            ctx.fillStyle = `${deep}33`;
            ctx.fillRect(0, h / 2 - 0.5, w, 1);
            return;
        }

        // Server peaks resampled to one per pixel column; the body stands in
        // for the RMS the lanes compute from the decoded buffer.
        const n = Math.max(1, Math.floor(w));
        const peak = new Float32Array(n), rms = new Float32Array(n);
        for (let i = 0; i < n; i++) {
            const x = (i / n) * (peaks.length - 1);
            const k = Math.floor(x), f = x - k;
            const v = peaks[k] * (1 - f) + (peaks[Math.min(peaks.length - 1, k + 1)] || 0) * f;
            peak[i] = v;
            rms[i] = v * 0.55;
        }
        // The faint accent at rest; the main one marks what has played.
        paintWave(ctx, n, w, h, peak, rms, faint, faint);
        if (isActive) {
            // Played part in the main colour, then the playhead.
            const px = Math.min(w - 1, Math.max(0, progress * w));
            ctx.globalCompositeOperation = 'source-atop';
            ctx.fillStyle = deep;
            ctx.fillRect(0, 0, px, h);
            ctx.globalCompositeOperation = 'source-over';
            ctx.fillStyle = theme.palette.text.primary;
            ctx.fillRect(px - 0.75, 2, 1.5, h - 4);
        }
    }, [peaks, isActive, progress, theme, width, colorIndex]);

    // Translate a pointer position into a 0..1 offset in the clip.
    const seekTo = useCallback((clientX) => {
        const canvas = canvasRef.current;
        if (!canvas || !onSeek) return;
        const rect = canvas.getBoundingClientRect();
        if (!rect.width) return;
        onSeek(fileName, (clientX - rect.left) / rect.width);
    }, [fileName, onSeek]);

    const endScrub = useCallback((e) => {
        scrubbingRef.current = false;
        // Capture is already gone if the pointer was cancelled by the browser.
        try { e.currentTarget.releasePointerCapture(e.pointerId); } catch { /* noop */ }
    }, []);

    return (
        <Box sx={[datasetStyles.waveCapsule, { opacity: failed ? 0.3 : 1 }]}>
            <canvas
                ref={canvasRef}
                style={{
                    width: '100%',
                    height: '100%',
                    display: 'block',
                    cursor: onSeek ? 'pointer' : 'default',
                    touchAction: 'none',
                }}
                title={onSeek ? 'Click or drag to scrub' : undefined}
                onPointerDown={(e) => {
                    if (!onSeek || e.button !== 0) return;
                    // Stops the row's text selection from kicking in mid-drag.
                    e.preventDefault();
                    // Pointer capture keeps the drag alive past the canvas edge.
                    try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* noop */ }
                    scrubbingRef.current = true;
                    seekTo(e.clientX);
                }}
                onPointerMove={(e) => { if (scrubbingRef.current) seekTo(e.clientX); }}
                onPointerUp={endScrub}
                onPointerCancel={endScrub}
            />
        </Box>
    );
}

// A project can hold thousands of clips, so the table only mounts the rows
// near the viewport; spacer rows stand in for the rest and keep the scrollbar
// honest. Row height is measured once per table width and treated as uniform:
// a taller row (long prompt, wrapped name) just shifts what follows it, which
// the overscan covers.
const CLIP_ROW_ESTIMATE = 100;
const CLIP_ROW_OVERSCAN = 8;

function scrollParent(el) {
    for (let node = el.parentElement; node; node = node.parentElement) {
        const { overflowY } = window.getComputedStyle(node);
        if ((overflowY === 'auto' || overflowY === 'scroll') && node.scrollHeight > node.clientHeight) return node;
    }
    return null;
}

function useClipWindow(count) {
    const bodyRef = useRef(null);
    const rowHeightRef = useRef(0);
    const measuredWidthRef = useRef(0);
    const [range, setRange] = useState(() => ({ start: 0, end: Math.min(count, 30), rowHeight: CLIP_ROW_ESTIMATE }));

    useLayoutEffect(() => {
        const body = bodyRef.current;
        if (!body) return undefined;
        let raf = 0;

        const update = () => {
            raf = 0;
            const bodyRect = body.getBoundingClientRect();
            // Small windows zoom the page, so on-screen pixels and layout
            // pixels differ; the spacers are sized in layout pixels.
            const scale = body.offsetHeight > 0 && bodyRect.height > 0 ? bodyRect.height / body.offsetHeight : 1;
            // Two neighbouring rows give the pitch, spacing included.
            if (!rowHeightRef.current || measuredWidthRef.current !== body.offsetWidth) {
                const rows = body.querySelectorAll('tr[data-clip-index]');
                if (rows.length >= 2) {
                    const pitch = (rows[1].getBoundingClientRect().top - rows[0].getBoundingClientRect().top) / scale;
                    if (pitch > 0) {
                        rowHeightRef.current = pitch;
                        measuredWidthRef.current = body.offsetWidth;
                    }
                }
            }
            const rowHeight = rowHeightRef.current || CLIP_ROW_ESTIMATE;
            const scroller = scrollParent(body);
            const box = scroller ? scroller.getBoundingClientRect() : null;
            const viewTop = Math.max(0, box ? box.top : 0);
            const viewBottom = Math.min(window.innerHeight, box ? box.bottom : window.innerHeight);
            const above = (viewTop - bodyRect.top) / scale;
            const start = Math.max(0, Math.min(count, Math.floor(above / rowHeight) - CLIP_ROW_OVERSCAN));
            const end = Math.max(start, Math.min(count,
                Math.ceil((above + Math.max(0, viewBottom - viewTop) / scale) / rowHeight) + CLIP_ROW_OVERSCAN));

            // A prompt being typed commits on blur; blur it before its row
            // scrolls out of the window, or the draft goes with the row.
            const active = document.activeElement;
            if (active && body.contains(active)) {
                const row = active.closest('tr[data-clip-index]');
                const index = row ? Number(row.getAttribute('data-clip-index')) : -1;
                if (index >= 0 && (index < start || index >= end)) active.blur();
            }
            setRange((prev) => (prev.start === start && prev.end === end && prev.rowHeight === rowHeight
                ? prev : { start, end, rowHeight }));
        };
        const schedule = () => { if (!raf) raf = requestAnimationFrame(update); };

        update();
        // Capture phase: whichever ancestor scrolls, the table hears it.
        document.addEventListener('scroll', schedule, { capture: true, passive: true });
        window.addEventListener('resize', schedule);
        const ro = new ResizeObserver(schedule);
        ro.observe(body);
        return () => {
            if (raf) cancelAnimationFrame(raf);
            document.removeEventListener('scroll', schedule, { capture: true });
            window.removeEventListener('resize', schedule);
            ro.disconnect();
        };
    }, [count]);

    const { rowHeight } = range;
    const start = Math.min(range.start, count);
    const end = Math.min(Math.max(range.end, start), count);
    return { bodyRef, start, end, padTop: start * rowHeight, padBottom: (count - end) * rowHeight };
}

function ClipSpacerRow({ height }) {
    if (!(height > 0)) return null;
    return (
        <tr aria-hidden="true">
            <td colSpan={4} style={{ height, padding: 0, border: 0 }} />
        </tr>
    );
}

// The annotation tools used to ride above this table as a `toolbar` prop;
// they now live in the InspectorRail beside it, so the table renders nothing
// but the table.
function ClipTable({ projectName, clips, playingFile, playProgress, onPlayToggle, onSeek, onPromptChange, onAnnotate, onDelete, onSlice, selectedFiles, onToggleSelected, onToggleSelectAll, disabled }) {
    const totalSelected = selectedFiles ? selectedFiles.size : 0;
    const allSelected = clips && clips.length > 0 && totalSelected === clips.length;
    const partiallySelected = totalSelected > 0 && !allSelected;
    const { bodyRef, start, end, padTop, padBottom } = useClipWindow(clips ? clips.length : 0);
    if (!clips || clips.length === 0) {
        return (
            <Paper variant="outlined" sx={{ borderRadius: '24px', overflow: 'hidden' }}>
                <Box sx={{ py: 4, textAlign: 'center', color: 'text.secondary' }}>
                    <Typography variant="body2">
                        No clips yet. Use “Add audio” to bring in a folder.
                    </Typography>
                </Box>
            </Paper>
        );
    }
    return (
        <Box>
            <TableContainer>
                <Table size="small" sx={datasetStyles.clipTable}>
                    <TableHead>
                        <TableRow>
                            <TableCell padding="checkbox">
                                <Checkbox
                                    size="small"
                                    checked={allSelected}
                                    indeterminate={partiallySelected}
                                    onChange={onToggleSelectAll}
                                    disabled={disabled || clips.length === 0}
                                />
                            </TableCell>
                            <TableCell sx={{ width: '40%' }}>File</TableCell>
                            <TableCell>Annotation</TableCell>
                            <TableCell sx={{ width: 132, textAlign: 'right' }}>Actions</TableCell>
                        </TableRow>
                    </TableHead>
                    <TableBody ref={bodyRef}>
                        <ClipSpacerRow height={padTop} />
                        {clips.slice(start, end).map((c, k) => (
                            <ClipRow
                                key={c.file_name}
                                colorIndex={start + k}
                                projectName={projectName}
                                clip={c}
                                isPlaying={playingFile === c.file_name}
                                playProgress={playingFile === c.file_name ? playProgress : 0}
                                onPlayToggle={onPlayToggle}
                                onSeek={onSeek}
                                onPromptChange={onPromptChange}
                                onAnnotate={onAnnotate}
                                onDelete={onDelete}
                                onSlice={onSlice}
                                selected={selectedFiles ? selectedFiles.has(c.file_name) : false}
                                onToggleSelected={onToggleSelected}
                                disabled={disabled}
                            />
                        ))}
                        <ClipSpacerRow height={padBottom} />
                    </TableBody>
                </Table>
            </TableContainer>
        </Box>
    );
}

// React.memo so the 60Hz audio-playhead ticks don't reconcile every row in
// the table. Custom comparator: skip if visual props didn't change. Callback
// identity intentionally ignored — they're stable in behavior, just inline
// arrows from the parent, and re-creating a row only to re-bind a click
// handler isn't worth the work. playProgress only matters on the active row.
const ClipRow = React.memo(function ClipRow({ projectName, clip, colorIndex, isPlaying, playProgress, onPlayToggle, onSeek, onPromptChange, onAnnotate, onDelete, onSlice, selected, onToggleSelected, disabled }) {
    const [draft, setDraft] = useState(clip.prompt);
    useEffect(() => { setDraft(clip.prompt); }, [clip.prompt]);

    const dirty = draft !== clip.prompt;

    return (
        <TableRow hover selected={selected} data-clip-index={colorIndex} sx={datasetStyles.clipRow(isPlaying)}>
            <TableCell padding="checkbox">
                <Checkbox
                    size="small"
                    checked={!!selected}
                    onChange={() => onToggleSelected && onToggleSelected(clip.file_name)}
                />
            </TableCell>
            <TableCell>
                {/* Name on top; the play button sits level with the waveform. */}
                <Stack spacing={0.75}>
                    {/* overflowWrap rather than break-all: a name only breaks
                        when it genuinely can't fit. */}
                    <Typography
                        variant="body2"
                        title={clip.file_name}
                        sx={datasetStyles.fileName}
                    >
                        {clip.file_name}
                    </Typography>
                    <Stack direction="row" alignItems="center" spacing={1.5}>
                        <IconButton
                            size="small"
                            onClick={() => onPlayToggle(clip.file_name)}
                            aria-label={isPlaying ? `Pause ${clip.file_name}` : `Play ${clip.file_name}`}
                            sx={datasetStyles.playButton(isPlaying)}
                        >
                            {isPlaying ? <PauseIcon size={13} fill="currentColor" /> : <PlayIcon size={13} fill="currentColor" />}
                        </IconButton>
                        <Box sx={{ flex: 1, minWidth: 0 }}>
                            <Waveform
                                projectName={projectName}
                                fileName={clip.file_name}
                                isActive={isPlaying}
                                progress={playProgress}
                                onSeek={onSeek}
                                colorIndex={colorIndex}
                            />
                        </Box>
                    </Stack>
                </Stack>
            </TableCell>
            <TableCell>
                <TextField
                    fullWidth
                    size="small"
                    multiline
                    minRows={2}
                    maxRows={4}
                    value={draft}
                    onChange={(e) => setDraft(e.target.value)}
                    onBlur={() => { if (dirty) onPromptChange(clip.file_name, draft); }}
                    placeholder="No prompt yet: write one or auto-annotate"
                    disabled={disabled}
                    inputProps={{ 'aria-label': `Prompt for ${clip.file_name}` }}
                    sx={datasetStyles.promptField(!draft.trim())}
                />
            </TableCell>
            <TableCell sx={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                <Tooltip title={TIPS.dataset.autoAnnotateClip}>
                    <span>
                        <IconButton
                            size="small"
                            onClick={() => onAnnotate(clip.file_name)}
                            disabled={disabled}
                            aria-label={`Auto-annotate ${clip.file_name}`}
                            sx={datasetStyles.rowActionWarm}
                        >
                            <WandSparkles size={16} />
                        </IconButton>
                    </span>
                </Tooltip>
                <Tooltip title={TIPS.dataset.sliceClip}>
                    <span>
                        <IconButton
                            size="small"
                            onClick={() => onSlice(clip.file_name)}
                            disabled={disabled}
                            aria-label={`Slice ${clip.file_name}`}
                            sx={datasetStyles.rowAction}
                        >
                            <ScissorsIcon size={16} />
                        </IconButton>
                    </span>
                </Tooltip>
                <Tooltip title={TIPS.dataset.removeClip}>
                    <span>
                        <IconButton
                            size="small"
                            onClick={() => onDelete(clip.file_name)}
                            disabled={disabled}
                            aria-label={`Remove ${clip.file_name}`}
                            sx={datasetStyles.rowAction}
                        >
                            <TrashIcon size={16} />
                        </IconButton>
                    </span>
                </Tooltip>
            </TableCell>
        </TableRow>
    );
}, (prev, next) => {
    if (prev.clip !== next.clip) return false;
    if (prev.disabled !== next.disabled) return false;
    if (prev.projectName !== next.projectName) return false;
    if (prev.colorIndex !== next.colorIndex) return false;
    if (prev.isPlaying !== next.isPlaying) return false;
    if (prev.selected !== next.selected) return false;
    // playProgress only matters when this row is the active one — inactive
    // rows always receive playProgress=0 from the parent, so they're skipped.
    if (next.isPlaying && prev.playProgress !== next.playProgress) return false;
    return true;
});

function CreateProjectDialog({ open, existingNames, onClose, onCreated }) {
    const [name, setName] = useState('');
    const [busy, setBusy] = useState(false);
    const [dialogError, setDialogError] = useState('');

    useEffect(() => {
        if (open) { setName(''); setDialogError(''); }
    }, [open]);

    const duplicate = existingNames.includes(name.trim());

    async function submit() {
        setDialogError('');
        setBusy(true);
        try {
            const { data } = await api.post('/api/projects', { name: name.trim() });
            await onCreated(data.name);
        } catch (e) {
            setDialogError(extractError(e, 'Failed to create project'));
        } finally {
            setBusy(false);
        }
    }

    return (
        <Dialog open={open} onClose={onClose} maxWidth="sm" fullWidth>
            <DialogTitle>New project</DialogTitle>
            <DialogContent>
                <Stack spacing={2} sx={{ pt: 1 }}>
                    <TextField
                        autoFocus
                        label="Project name"
                        value={name}
                        onChange={(e) => setName(e.target.value)}
                        helperText="Letters, digits, spaces, dashes, underscores, dots. Becomes a folder name on disk."
                        error={duplicate}
                    />
                    {duplicate && (
                        <Typography variant="caption" color="error">
                            A project with this name already exists.
                        </Typography>
                    )}
                    {dialogError && <Alert severity="error">{dialogError}</Alert>}
                </Stack>
            </DialogContent>
            <DialogActions>
                <Button onClick={onClose} disabled={busy}>Cancel</Button>
                <Button
                    variant="contained"
                    onClick={submit}
                    disabled={busy || !name.trim() || duplicate}
                >
                    Create
                </Button>
            </DialogActions>
        </Dialog>
    );
}

const fmtBytes = (n) => {
    if (!n && n !== 0) return '';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let v = n;
    let u = 0;
    while (v >= 1000 && u < units.length - 1) { v /= 1000; u += 1; }
    return `${v.toFixed(v < 10 && u > 0 ? 1 : 0)} ${units[u]}`;
};

/**
 * Add audio.
 *
 * Choosing the folder is the whole job, so it's the only thing on screen
 * until it's done — and once a folder is picked the dialog says what's
 * actually in it rather than echoing back a path. The copy/link choice
 * follows, Link ticked, phrased by what it costs you, using the real size of
 * the folder you just chose.
 */
function IngestDialog({ open, projectName, onClose, onIngested, isDocker = false }) {
    const [folder, setFolder] = useState('');
    // Linking is the default (You, 1 Dec): it costs no disk. Where a link
    // can't be made (Windows without Developer Mode) the backend copies.
    // Docker always copies, so it never offers the choice.
    const defaultMode = isDocker ? 'copy' : 'symlink';
    const [mode, setMode] = useState(defaultMode);
    const [scan, setScan] = useState(null);      // { file_count, total_bytes }
    const [scanning, setScanning] = useState(false);
    const [busy, setBusy] = useState(false);
    const [uploading, setUploading] = useState(false);
    const [uploadInfo, setUploadInfo] = useState('');
    const [dialogError, setDialogError] = useState('');
    const uploadInputRef = useRef(null);

    useEffect(() => {
        if (open) {
            setFolder('');
            setScan(null);
            setMode(defaultMode);
            setDialogError('');
            setUploadInfo('');
        }
    }, [open, defaultMode]);

    // What's actually in there — counted with the same walker the ingest
    // uses, so the number on the button is the number you'll get.
    const scanFolder = useCallback(async (path) => {
        setScanning(true);
        try {
            const { data } = await api.post('/api/folder-scan', { folder_path: path });
            setScan(data);
            if (data.file_count === 0) {
                setDialogError('No audio files in that folder. Pick another one.');
            }
        } catch (e) {
            // A failed count isn't fatal — the ingest can still go ahead.
            setScan(null);
        } finally {
            setScanning(false);
        }
    }, []);

    async function pick() {
        setDialogError('');
        try {
            const { data } = await api.post('/api/pick-folder', {});
            if (data?.path) {
                setFolder(data.path);
                scanFolder(data.path);
            // A response with no path but an error means no picker tool was
            // available (not a user cancel) — show it so the button isn't dead.
            } else if (data?.error) setDialogError(data.error);
        } catch (e) {
            setDialogError(extractError(e, 'Folder picker failed'));
        }
    }

    // Docker/web mode: the backend has no display server, so a native folder
    // dialog can't work. Upload the folder through the browser instead — the
    // audio is staged server-side under uploads/ and the returned staging path
    // feeds the same ingest flow as a locally picked folder.
    async function uploadFolder(fileList) {
        // Filter to audio up front (mirrors the backend's accepted set) so
        // artwork/project clutter doesn't count against the request size and
        // multipart part limits.
        // Keep in step with AUDIO_EXTENSIONS in app/core/audio/decode.py.
        const AUDIO_EXTS = ['.wav', '.mp3', '.flac', '.ogg', '.opus', '.aif', '.aiff', '.m4a', '.aac'];
        const files = Array.from(fileList || []).filter((f) =>
            AUDIO_EXTS.some((ext) => f.name.toLowerCase().endsWith(ext)));
        if (!files.length) {
            setDialogError('No audio files found in the selected folder.');
            return;
        }
        setUploading(true);
        setDialogError('');
        setUploadInfo('');
        try {
            const form = new FormData();
            for (const f of files) {
                form.append('files', f);
                form.append('rel_paths', f.webkitRelativePath || f.name);
            }
            const { data } = await api.post('/api/upload-folder', form);
            setFolder(data.path);
            setUploadInfo(`${data.file_count} audio file${data.file_count === 1 ? '' : 's'} uploaded`);
            setScan({
                file_count: data.file_count,
                total_bytes: files.reduce((sum, f) => sum + (f.size || 0), 0),
            });
        } catch (e) {
            setDialogError(extractError(e, 'Folder upload failed'));
        } finally {
            setUploading(false);
        }
    }

    async function submit() {
        if (!projectName) return;
        setBusy(true);
        setDialogError('');
        try {
            await api.post(
                `/api/projects/${encodeURIComponent(projectName)}/ingest`,
                { folder_path: folder, mode },
            );
            await onIngested();
        } catch (e) {
            setDialogError(extractError(e, 'Ingest failed'));
        } finally {
            setBusy(false);
        }
    }

    const busyAny = busy || uploading || scanning;
    const count = scan?.file_count;
    const sizeLabel = scan ? fmtBytes(scan.total_bytes) : '';
    const hasAudio = !scan || scan.file_count > 0;
    const chooseLabel = isDocker
        ? (uploading ? 'Uploading…' : 'Choose a folder to upload')
        : 'Choose a folder';

    const openPicker = () => {
        if (isDocker) uploadInputRef.current?.click();
        else pick();
    };

    return (
        <Dialog open={open} onClose={onClose} maxWidth="sm" fullWidth>
            <DialogTitle>Add audio to &ldquo;{projectName}&rdquo;</DialogTitle>
            <DialogContent>
                <Stack spacing={2} sx={{ pt: 1 }}>
                    {isDocker && (
                        <input
                            ref={uploadInputRef}
                            type="file"
                            webkitdirectory=""
                            multiple
                            style={{ display: 'none' }}
                            onChange={(e) => { uploadFolder(e.target.files); e.target.value = ''; }}
                        />
                    )}

                    {/* Picking the folder is the whole job until it's done, so
                        it gets the full width and the primary weight — not a
                        small outlined button beside a greyed-out "Add". */}
                    <ButtonBase
                        onClick={openPicker}
                        disabled={busyAny}
                        sx={{
                            width: '100%',
                            flexDirection: 'column',
                            gap: 0.75,
                            px: 2,
                            py: folder ? 2 : 3.5,
                            borderRadius: 2,
                            border: '1px dashed',
                            borderColor: folder ? 'primary.main' : 'divider',
                            bgcolor: folder ? 'action.selected' : 'transparent',
                            transition: 'border-color .15s, background-color .15s',
                            '&:hover': { borderColor: 'primary.main', bgcolor: 'action.hover' },
                        }}
                    >
                        <Box sx={{ display: 'flex', color: folder ? 'primary.main' : 'text.secondary' }}>
                            {uploading || scanning
                                ? <CircularProgress size={22} />
                                : <FolderOpenIcon size={22} />}
                        </Box>

                        {folder ? (
                            <>
                                <Typography variant="body2" sx={{ color: 'primary.dark', fontWeight: 600 }}>
                                    {scanning
                                        ? 'Counting audio…'
                                        : count != null
                                            ? `${count} audio file${count === 1 ? '' : 's'}${sizeLabel ? ` · ${sizeLabel}` : ''}`
                                            : 'Folder selected'}
                                </Typography>
                                <Typography
                                    variant="caption"
                                    color="text.secondary"
                                    sx={{ wordBreak: 'break-all', textAlign: 'center' }}
                                >
                                    {folder}
                                </Typography>
                                <Typography variant="caption" color="text.disabled">
                                    Click to choose a different folder
                                </Typography>
                            </>
                        ) : (
                            <>
                                <Typography variant="body2" sx={{ fontWeight: 600 }}>{chooseLabel}</Typography>
                                <Typography variant="caption" color="text.secondary">
                                    Every audio file inside it, including subfolders
                                </Typography>
                            </>
                        )}
                    </ButtonBase>

                    {/* Web uploads are staged copies already — symlinking into the
                        staging dir would break, so the mode choice is desktop-only
                        and Docker always ingests with the default 'copy'. */}
                    {!isDocker && (
                        <FormControl disabled={busyAny}>
                            <RadioGroup value={mode} onChange={(e) => setMode(e.target.value)}>
                                <FormControlLabel
                                    value="copy"
                                    control={<Radio size="small" />}
                                    label={
                                        <Typography variant="body2">
                                            Copy into the project
                                            <Typography component="span" variant="body2" color="text.secondary">
                                                {sizeLabel ? ` — uses ${sizeLabel} of disk, originals untouched`
                                                           : ' — duplicates the audio, originals untouched'}
                                            </Typography>
                                        </Typography>
                                    }
                                />
                                <FormControlLabel
                                    value="symlink"
                                    control={<Radio size="small" />}
                                    label={
                                        <Typography variant="body2">
                                            Link to the originals
                                            <Typography component="span" variant="body2" color="text.secondary">
                                                {sizeLabel ? ` — saves ${sizeLabel}, breaks if you move them`
                                                           : ' — saves disk, breaks if you move them'}
                                            </Typography>
                                        </Typography>
                                    }
                                />
                            </RadioGroup>
                        </FormControl>
                    )}

                    {dialogError && <Alert severity="error">{dialogError}</Alert>}
                </Stack>
            </DialogContent>
            <DialogActions>
                <Button onClick={onClose} disabled={busy || uploading}>Cancel</Button>
                <Button
                    variant="contained"
                    onClick={submit}
                    disabled={busyAny || !folder || !hasAudio}
                >
                    {busy
                        ? 'Adding…'
                        : count != null
                            ? `Add ${count} clip${count === 1 ? '' : 's'}`
                            : 'Add'}
                </Button>
            </DialogActions>
        </Dialog>
    );
}

function SliceDialog({ open, projectName, fileName, onClose, onSliced }) {
    const [target, setTarget] = useState(30);
    const [overlap, setOverlap] = useState(0);
    const [strategy, setStrategy] = useState('hard');
    const [duration, setDuration] = useState(null);
    const [busy, setBusy] = useState(false);
    const [dialogError, setDialogError] = useState('');

    useEffect(() => {
        if (!open) return;
        setTarget(30);
        setOverlap(0);
        setStrategy('hard');
        setDialogError('');
        setDuration(null);
        if (!projectName || !fileName) return;
        // Reuse the peaks endpoint to pull duration cheaply (cached server-side).
        api.get(`/api/projects/${encodeURIComponent(projectName)}/clip/${encodeURIComponent(fileName)}/peaks?n=20`)
            .then(({ data }) => setDuration(data?.duration || null))
            .catch(() => setDuration(null));
    }, [open, projectName, fileName]);

    const stepSec = Math.max(0.5, target - overlap);
    const estChildren = duration && target > 0 ? Math.max(1, Math.ceil(duration / stepSec)) : null;
    const tooShort = duration !== null && duration <= target;

    async function submit() {
        setBusy(true);
        setDialogError('');
        try {
            await api.post(
                `/api/projects/${encodeURIComponent(projectName)}/clip/${encodeURIComponent(fileName)}/slice`,
                { target_duration: target, overlap_sec: overlap, strategy },
            );
            await onSliced();
            onClose();
        } catch (e) {
            setDialogError(extractError(e, 'Slice failed'));
        } finally {
            setBusy(false);
        }
    }

    return (
        <Dialog open={open} onClose={busy ? undefined : onClose} maxWidth="sm" fullWidth>
            <DialogTitle>Slice {fileName || ''}</DialogTitle>
            <DialogContent>
                <Stack spacing={2.5} sx={{ pt: 1 }}>
                    <Typography variant="body2" color="text.secondary">
                        The original file will be replaced by the children on disk. Children inherit this clip's annotation. They stay in the project until you Create Dataset (Delete reverts them).
                    </Typography>

                    <Stack direction="row" spacing={2}>
                        <TextField
                            label="Target duration (sec)"
                            type="number"
                            size="small"
                            value={target}
                            onChange={(e) => setTarget(Math.max(0.5, parseFloat(e.target.value) || 0))}
                            inputProps={{ step: 0.5, min: 0.5, max: 60 }}
                            fullWidth
                        />
                        <TextField
                            label="Overlap (sec)"
                            type="number"
                            size="small"
                            value={overlap}
                            onChange={(e) => setOverlap(Math.max(0, parseFloat(e.target.value) || 0))}
                            inputProps={{ step: 0.1, min: 0, max: Math.max(0, target - 0.5) }}
                            fullWidth
                            helperText="Head-overlap on every child after the first"
                        />
                    </Stack>

                    <FormControl>
                        <Typography variant="body2" gutterBottom>Where each cut should land:</Typography>
                        <RadioGroup value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                            <FormControlLabel
                                value="hard"
                                control={<Radio size="small" />}
                                label={<Typography variant="body2">Hard cut — exact intervals; fastest, can split mid-note</Typography>}
                            />
                            <FormControlLabel
                                value="transient"
                                control={<Radio size="small" />}
                                label={<Typography variant="body2">Transient-aware — snaps each cut to the nearest onset (good for drums / rhythmic)</Typography>}
                            />
                            <FormControlLabel
                                value="silence"
                                control={<Radio size="small" />}
                                label={<Typography variant="body2">Silence-aware — snaps to the quietest moment in each window (good for melodic / phrased)</Typography>}
                            />
                        </RadioGroup>
                    </FormControl>

                    {duration !== null && (
                        <Typography variant="caption" color="text.secondary">
                            Source: {duration.toFixed(1)}s
                            {estChildren !== null && !tooShort && ` · ~${estChildren} children at this setting`}
                            {tooShort && ' · already shorter than the target — nothing to slice'}
                        </Typography>
                    )}

                    {dialogError && <Alert severity="error">{dialogError}</Alert>}
                </Stack>
            </DialogContent>
            <DialogActions>
                <Button onClick={onClose} disabled={busy}>Cancel</Button>
                <Button
                    variant="contained"
                    onClick={submit}
                    disabled={busy || tooShort || target <= 0 || overlap >= target}
                >
                    {busy ? 'Slicing…' : 'Slice'}
                </Button>
            </DialogActions>
        </Dialog>
    );
}

// ---------- utils ----------------------------------------------------------


// A rejected play() that the <audio> element's onError deals with (unplayable
// format), or that only means a newer source replaced this one.
function isHandledPlayError(err) {
    return err?.name === 'NotSupportedError' || err?.name === 'AbortError';
}
