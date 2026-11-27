import React, { useEffect, useState } from 'react';
import { Box, Button, Typography } from '@mui/material';
import api from '../api';
import { LicenseViewer } from './StarterCard';
import { SettingsPage } from './SettingsPage';

const LICENSES_URL = 'https://github.com/MAz-Codes/Fragmenta/tree/main/licenses';
const LINK_SX = { color: 'primary.dark', textDecoration: 'underline' };

/**
 * Settings → Licenses: the notices the model licenses require (Stability AI
 * Community License §IV(a) and Google's Gemma notice for the T5Gemma text
 * encoder), Fragmenta's own license line, and the reader with the full texts.
 * "Powered by Stability AI" itself stays on the About page.
 */
export default function LicensesPanel({ open }) {
    const [licenses, setLicenses] = useState(null);
    const [reading, setReading] = useState(false);

    useEffect(() => {
        if (!open || licenses) return undefined;
        let cancelled = false;
        api.get('/api/starter')
            .then(({ data }) => { if (!cancelled) setLicenses(data.licenses || []); })
            .catch(() => { if (!cancelled) setLicenses([]); });
        return () => { cancelled = true; };
    }, [open, licenses]);

    return (
        <SettingsPage title="Licenses">
        <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
            <Typography variant="body2">
                Fragmenta is free software under the AGPL-3.0, provided as is, without warranty.
            </Typography>
            <Typography variant="body2" color="text.secondary">
                "This Stability AI Model is licensed under the{' '}
                <Typography component="a" variant="inherit" href="https://stability.ai/community-license-agreement"
                    target="_blank" rel="noopener noreferrer" sx={LINK_SX}>
                    Stability AI Community License
                </Typography>, Copyright © Stability AI Ltd. All Rights Reserved"
            </Typography>
            <Typography variant="body2" color="text.secondary">
                Includes Google's T5Gemma text encoder. Gemma is provided under and subject to the
                Gemma Terms of Use found at{' '}
                <Typography component="a" variant="inherit" href="https://ai.google.dev/gemma/terms"
                    target="_blank" rel="noopener noreferrer" sx={LINK_SX}>
                    ai.google.dev/gemma/terms
                </Typography>
            </Typography>
            <Box>
                {licenses && licenses.length === 0 ? (
                    <Typography component="a" variant="body2" href={LICENSES_URL}
                        target="_blank" rel="noopener noreferrer" sx={LINK_SX}>
                        Licenses and use policies
                    </Typography>
                ) : (
                    <Button variant="contained" disabled={!licenses} onClick={() => setReading(true)}>
                        Read the terms and licenses
                    </Button>
                )}
            </Box>
            <LicenseViewer open={reading} onClose={() => setReading(false)} licenses={licenses || []} />
        </Box>
        </SettingsPage>
    );
}
