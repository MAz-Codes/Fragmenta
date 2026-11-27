// Dropdowns and menus on a zoomed page.
//
// index.html zooms the whole page down on windows smaller than 1650x960. MUI
// places a menu from getBoundingClientRect(), which on current Chromium and
// WebKit answers in on-screen px, and writes the result as `top`/`left`, which
// the page zoom then shrinks again. So every menu landed up and to the left of
// its field, further the further the field was from the corner.
//
// Each time MUI writes a menu's position, this turns it back into the px the
// zoomed page lays out in. The scale between the two is measured, not assumed,
// so an engine that reports layout px (scale 1) is left alone.

const measuredScale = () => {
    const probe = document.createElement('div');
    probe.style.cssText = 'position:fixed;left:0;top:0;width:100px;height:100px;visibility:hidden;pointer-events:none';
    document.body.append(probe);
    const scale = probe.getBoundingClientRect().width / 100;
    probe.remove();
    return scale || 1;
};

// What this module last wrote on each paper, to tell its own writes from MUI's.
const corrected = new WeakMap();

// MUI's `top`/`left` put the paper's transform origin (in the paper's own layout
// px, which it also writes as `transform-origin`) on a point of the field it
// measured in on-screen px. Only that point needs converting.
const correct = (paper) => {
    const { top, left } = paper.style;
    if (!top.endsWith('px') || !left.endsWith('px')) return;
    const ours = corrected.get(paper);
    if (ours && ours.top === top && ours.left === left) return;
    const scale = measuredScale();
    if (Math.abs(scale - 1) < 0.005) return;
    const [originX = 0, originY = 0] = (paper.style.transformOrigin || '').split(' ').map(parseFloat)
        .map((n) => (Number.isFinite(n) ? n : 0));
    // Keep the paper inside the window, in layout px (the window is 1/scale as big in those).
    const margin = 8;
    const within = (value, size, room) => Math.max(margin, Math.min(value, room - size - margin));
    const x = (parseFloat(left) + originX) / scale - originX;
    const y = (parseFloat(top) + originY) / scale - originY;
    paper.style.left = `${Math.round(within(x, paper.offsetWidth, window.innerWidth / scale))}px`;
    paper.style.top = `${Math.round(within(y, paper.offsetHeight, window.innerHeight / scale))}px`;
    corrected.set(paper, { top: paper.style.top, left: paper.style.left });
};

const isPaper = (node) => node.nodeType === 1 && node.classList.contains('MuiPopover-paper');

export function installZoomedPopoverFix() {
    if (typeof MutationObserver === 'undefined') return;
    new MutationObserver((changes) => {
        for (const change of changes) {
            if (change.type === 'attributes') {
                if (isPaper(change.target)) correct(change.target);
            } else {
                for (const node of change.addedNodes) {
                    if (node.nodeType !== 1) continue;
                    if (isPaper(node)) correct(node);
                    else node.querySelectorAll?.('.MuiPopover-paper').forEach(correct);
                }
            }
        }
    }).observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ['style'] });
}
