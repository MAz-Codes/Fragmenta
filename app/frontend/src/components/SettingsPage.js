import React from 'react';
import { Box, Typography } from '@mui/material';
import { appStyles } from '../theme';

// The one pattern every Settings tab follows: a page title, small-caps section
// labels, body2 text, and upright grey caption hints. A tab's main action is the
// filled pill; everything else is the outlined (grey) one.
export const hintProps = { variant: 'caption', color: 'text.secondary' };

export function SettingsPage({ title, children }) {
    return (
        <Box>
            <Typography variant="h6" sx={{ mb: 2 }}>{title}</Typography>
            {children}
        </Box>
    );
}

export function SectionLabel({ children, sx }) {
    return (
        <Typography component="div" sx={[appStyles.fieldCaps, { mb: 0.75 }, sx]}>
            {children}
        </Typography>
    );
}
