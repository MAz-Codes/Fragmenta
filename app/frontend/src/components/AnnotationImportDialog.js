import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
    Alert,
    Box,
    Button,
    Checkbox,
    CircularProgress,
    Dialog,
    DialogActions,
    DialogContent,
    DialogTitle,
    FormControl,
    InputLabel,
    ListItemText,
    MenuItem,
    Select,
    Stack,
    ToggleButton,
    ToggleButtonGroup,
    Typography,
} from '@mui/material';
import api from '../api';
import { extractError } from '../utils/errors';

export const ANNOTATION_FILE_TYPES = '.csv,.tsv,.tab,.txt,.json,.jsonl,.ndjson';

const MODES = [
    { id: 'empty', label: 'Fill empty only' },
    { id: 'replace', label: 'Replace' },
    { id: 'append', label: 'Add after' },
];

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/**
 * Import annotations from a metadata file (CSV, TSV, JSON, JSON Lines).
 *
 * The backend reads the file and says what an import would do; this dialog
 * shows that and lets the user correct the two guessed columns before
 * anything changes. The file is small, so it is simply sent again with each
 * change instead of being kept on the server.
 *
 * Props: file (File | null — the dialog is open while set), projectName,
 *        onClose, onImported(responseData)
 */
export default function AnnotationImportDialog({ file, projectName, onClose, onImported }) {
    const [preview, setPreview] = useState(null);
    const [choice, setChoice] = useState({ mode: 'empty' });   // file_column, text_column, extra_columns, mode
    const [loading, setLoading] = useState(false);
    const [applying, setApplying] = useState(false);
    const [error, setError] = useState('');
    const latest = useRef(0);

    const send = useCallback(async (options, apply) => {
        const form = new FormData();
        form.append('file', file);
        if (options.file_column) form.append('file_column', options.file_column);
        if (options.text_column !== undefined) form.append('text_column', options.text_column || '');
        if (options.extra_columns) form.append('extra_columns', JSON.stringify(options.extra_columns));
        form.append('mode', options.mode || 'empty');
        if (apply) form.append('apply', '1');
        const { data } = await api.post(
            `/api/projects/${encodeURIComponent(projectName)}/annotations/import`, form);
        return data;
    }, [file, projectName]);

    const refresh = useCallback(async (options) => {
        const ticket = ++latest.current;
        setLoading(true);
        setError('');
        try {
            const data = await send(options, false);
            if (ticket !== latest.current) return;
            setPreview(data);
            setChoice({
                file_column: data.file_column,
                text_column: data.text_column || '',
                extra_columns: data.extra_columns || [],
                mode: options.mode || 'empty',
            });
        } catch (e) {
            if (ticket !== latest.current) return;
            setError(extractError(e, "Couldn't read this file"));
        } finally {
            if (ticket === latest.current) setLoading(false);
        }
    }, [send]);

    useEffect(() => {
        if (!file) return;
        setPreview(null);
        setChoice({ mode: 'empty' });
        refresh({ mode: 'empty' });
    }, [file, refresh]);

    if (!file) return null;

    const change = (patch) => {
        const next = { ...choice, ...patch };
        // A column can't be both the file name or description and an extra.
        next.extra_columns = (next.extra_columns || [])
            .filter((c) => c !== next.file_column && c !== next.text_column);
        setChoice(next);
        refresh(next);
    };

    const apply = async () => {
        setApplying(true);
        setError('');
        try {
            onImported(await send(choice, true));
        } catch (e) {
            setError(extractError(e, 'Import failed'));
        } finally {
            setApplying(false);
        }
    };

    const p = preview;
    const busy = loading || applying;
    const columns = p ? p.columns : [];
    const extras = columns.filter((c) => c !== choice.file_column && c !== choice.text_column);

    return (
        <Dialog open onClose={busy ? undefined : onClose} maxWidth="sm" fullWidth>
            <DialogTitle>Import annotations</DialogTitle>
            <DialogContent>
                <Stack spacing={2} sx={{ pt: 1 }}>
                    <Typography variant="body2" color="text.secondary" sx={{ wordBreak: 'break-all' }}>
                        {file.name}{p ? ` · ${plural(p.rows, 'row', 'rows')}` : ''}
                    </Typography>

                    {!p && loading && (
                        <Box sx={{ display: 'flex', justifyContent: 'center', py: 3 }}>
                            <CircularProgress size={22} />
                        </Box>
                    )}

                    {p && (
                        <>
                            <Box sx={{ display: 'flex', gap: 1.5 }}>
                                <FormControl size="small" fullWidth disabled={applying}>
                                    <InputLabel id="annot-file-col">File names</InputLabel>
                                    <Select
                                        labelId="annot-file-col"
                                        label="File names"
                                        value={choice.file_column || ''}
                                        onChange={(e) => change({ file_column: e.target.value })}
                                    >
                                        {columns.map((c) => <MenuItem key={c} value={c}>{c}</MenuItem>)}
                                    </Select>
                                </FormControl>
                                <FormControl size="small" fullWidth disabled={applying}>
                                    <InputLabel id="annot-text-col">Descriptions</InputLabel>
                                    <Select
                                        labelId="annot-text-col"
                                        label="Descriptions"
                                        value={choice.text_column || ''}
                                        onChange={(e) => change({ text_column: e.target.value })}
                                    >
                                        {columns.filter((c) => c !== choice.file_column)
                                            .map((c) => <MenuItem key={c} value={c}>{c}</MenuItem>)}
                                    </Select>
                                </FormControl>
                            </Box>

                            {extras.length > 0 && (
                                <FormControl size="small" fullWidth disabled={applying}>
                                    <InputLabel id="annot-extra-cols">Also add (optional)</InputLabel>
                                    <Select
                                        labelId="annot-extra-cols"
                                        label="Also add (optional)"
                                        multiple
                                        value={choice.extra_columns || []}
                                        onChange={(e) => change({ extra_columns: e.target.value })}
                                        renderValue={(v) => v.join(', ')}
                                    >
                                        {extras.map((c) => (
                                            <MenuItem key={c} value={c}>
                                                <Checkbox size="small" checked={(choice.extra_columns || []).includes(c)} />
                                                <ListItemText primary={c} />
                                            </MenuItem>
                                        ))}
                                    </Select>
                                </FormControl>
                            )}

                            <ToggleButtonGroup
                                exclusive
                                fullWidth
                                size="small"
                                value={choice.mode}
                                onChange={(_e, v) => { if (v) change({ mode: v }); }}
                                disabled={applying}
                            >
                                {MODES.map((m) => <ToggleButton key={m.id} value={m.id}>{m.label}</ToggleButton>)}
                            </ToggleButtonGroup>

                            <Box sx={{ opacity: loading ? 0.5 : 1, transition: 'opacity .15s' }}>
                                <Typography variant="body2" sx={{ fontWeight: 600 }}>
                                    {p.matched} of {plural(p.clip_count, 'clip', 'clips')} found in the file
                                    {p.will_change !== p.matched ? ` · ${p.will_change} will change` : ''}
                                </Typography>
                                {p.kept > 0 && (
                                    <Typography variant="body2" color="text.secondary">
                                        {plural(p.kept, 'clip keeps', 'clips keep')} the annotation already written.
                                    </Typography>
                                )}
                                {p.sample && p.sample[0] && (
                                    <Typography variant="body2" color="text.secondary" sx={{ mt: 0.5, wordBreak: 'break-word' }}>
                                        {p.sample[0].file_name}: &ldquo;{p.sample[0].text}&rdquo;
                                    </Typography>
                                )}
                                <NameList
                                    count={p.unmatched_clip_count}
                                    names={p.unmatched_clips}
                                    label={(n) => `${plural(n, 'clip has', 'clips have')} no row in the file`}
                                />
                                <NameList
                                    count={p.unmatched_row_count}
                                    names={p.unmatched_rows}
                                    label={(n) => `${plural(n, 'row matches', 'rows match')} no clip`}
                                />
                                <NameList
                                    count={p.ambiguous_count}
                                    names={p.ambiguous}
                                    label={(n) => `${plural(n, 'row fits', 'rows fit')} more than one clip, skipped`}
                                />
                            </Box>
                        </>
                    )}

                    {error && <Alert severity="error">{error}</Alert>}
                </Stack>
            </DialogContent>
            <DialogActions>
                <Button onClick={onClose} disabled={applying}>Cancel</Button>
                <Button
                    variant="contained"
                    onClick={apply}
                    disabled={busy || !p || p.will_change === 0}
                    startIcon={applying ? <CircularProgress size={16} color="inherit" /> : null}
                >
                    {p && p.will_change > 0 ? `Import ${p.will_change}` : 'Import'}
                </Button>
            </DialogActions>
        </Dialog>
    );
}

// "13 clips have no row in the file" with the names behind a click.
function NameList({ count, names, label }) {
    const [open, setOpen] = useState(false);
    if (!count) return null;
    return (
        <Box sx={{ mt: 0.5 }}>
            <Typography
                variant="body2"
                color="text.secondary"
                onClick={() => setOpen((o) => !o)}
                sx={{ cursor: 'pointer', textDecoration: 'underline', textUnderlineOffset: 3, display: 'inline' }}
            >
                {label(count)}
            </Typography>
            {open && (
                <Typography
                    variant="caption"
                    color="text.secondary"
                    component="div"
                    sx={{ mt: 0.5, maxHeight: 120, overflowY: 'auto', wordBreak: 'break-all' }}
                >
                    {names.join(', ')}{count > names.length ? `, and ${count - names.length} more` : ''}
                </Typography>
            )}
        </Box>
    );
}
