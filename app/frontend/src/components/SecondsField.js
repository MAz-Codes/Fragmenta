import React, { useEffect, useState } from 'react';
import { Box, InputBase } from '@mui/material';
import { appStyles } from '../theme';

/**
 * A seconds readout you can type into ("10 s"). Typing doesn't move the value
 * until Enter or leaving the field; then it's clamped to [min, max] and
 * rounded to 0.1 s. Escape or an unreadable entry puts the old value back.
 */
export default function SecondsField({ value, onChange, min = 1, max, ariaLabel = 'Seconds' }) {
    const [draft, setDraft] = useState(String(value));
    const [editing, setEditing] = useState(false);

    useEffect(() => { if (!editing) setDraft(String(value)); }, [value, editing]);

    const commit = () => {
        setEditing(false);
        const n = parseFloat(draft.replace(',', '.'));
        if (!Number.isFinite(n)) { setDraft(String(value)); return; }
        const clamped = Math.min(max, Math.max(min, Math.round(n * 10) / 10));
        setDraft(String(clamped));
        if (clamped !== value) onChange(clamped);
    };

    return (
        <Box component="span" sx={{ ...appStyles.bigValue, display: 'inline-flex', alignItems: 'baseline', justifyContent: 'flex-end', gap: 0.5 }}>
            <InputBase
                value={draft}
                onFocus={(e) => { setEditing(true); e.target.select(); }}
                onChange={(e) => setDraft(e.target.value)}
                onBlur={commit}
                onKeyDown={(e) => {
                    if (e.key === 'Enter') e.target.blur();
                    if (e.key === 'Escape') { setDraft(String(value)); setEditing(false); e.target.blur(); }
                }}
                inputProps={{
                    inputMode: 'decimal',
                    'aria-label': ariaLabel,
                    size: Math.max(2, draft.length),
                    style: { textAlign: 'right', padding: '1px 4px' },
                }}
                sx={(t) => ({
                    font: 'inherit',
                    borderRadius: '8px',
                    border: '1px solid transparent',
                    transition: 'border-color .15s, background-color .15s',
                    '&:hover': { borderColor: t.palette.divider },
                    '&.Mui-focused': { borderColor: t.palette.text.secondary, backgroundColor: t.palette.background.paper },
                })}
            />
            <span>s</span>
        </Box>
    );
}
