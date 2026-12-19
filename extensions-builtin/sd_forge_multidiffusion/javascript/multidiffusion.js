/* global gradioApp, onAfterUiUpdate, currentImg2imgSourceResolution */
function multidiffusionInput(tab, side) {
    return Number(gradioApp().querySelector(`#${tab}_${side} input[type=number]`)?.value || 0);
}

// Called by the two size buttons. Never replace a valid tile with 0x0.
function multidiffusionSize(tab, width, height) {
    const source = tab === 'img2img' ? currentImg2imgSourceResolution()
        : ['width', 'height'].map(side => multidiffusionInput(tab, side));
    if (!source[0] || !source[1]) return [width, height];
    return source.slice(0, 2).map(v => Math.min(8192, Math.ceil(v / 16) * 16));
}

function multidiffusionGrid(w, h, tw, th, overlap, limit) {
    // Estimate in pixels. At sampling time the model aligns the grid to latent patches.
    tw = Math.min(w, tw);
    th = Math.min(h, th);
    overlap = Math.min(overlap, Math.max(0, Math.min(tw, th) - 16));
    const cols = Math.ceil((w - overlap) / (tw - overlap));
    const rows = Math.ceil((h - overlap) / (th - overlap));
    const tiles = cols * rows;
    const batches = Math.ceil(tiles / limit);
    const perBatch = Math.ceil(tiles / batches);
    const last = tiles - (batches - 1) * perBatch;
    const groups = batches <= 6 ? Array(batches - 1).fill(perBatch).concat(last).join(' + ')
        : `${batches - 1} × ${perBatch} + ${last}`;
    return `${w}×${h} · ${cols}×${rows} grid · ${tiles} tile${tiles === 1 ? '' : 's'} · ${batches} batch${batches === 1 ? '' : 'es'} (${groups})`;
}

function updateMultidiffusionGrid(tab) {
    const root = gradioApp();
    const prefix = tab + '_multidiffusion';
    const panel = root.getElementById(prefix + '_grid');
    if (!panel || !panel.getClientRects().length) return;
    const [tw, th, overlap, limit] = ['width', 'height', 'overlap', 'batch'].map(side => multidiffusionInput(prefix, side));
    if (!(tw > 0 && th > 0 && limit >= 1)) return;
    const summary = (w, h) => multidiffusionGrid(w, h, tw, th, overlap, limit);
    const resizeBy = tab === 'img2img' && root.getElementById('img2img_tab_resize_by')?.getClientRects().length;
    const mode = root.querySelector('#' + prefix + '_passes input:checked')?.value;
    const lines = [];
    if (tab === 'img2img' || mode !== 'Hires pass only') {
        const [w, h] = resizeBy ? [...root.querySelectorAll('#img2img_scale_resolution_preview .resolution')].at(-1)?.textContent.split('x').map(Number) || []
            : ['width', 'height'].map(side => multidiffusionInput(tab, side));
        lines.push(w && h ? summary(w, h) : 'Select an input image to see the tile grid.');
    }
    if (tab === 'txt2img' && mode !== 'First pass only') {
        const sizes = [...root.querySelectorAll('#txtimg_hr_finalres .resolution')];
        if (sizes.length === 2) lines.push('Hires ' + summary(...sizes[1].textContent.split('x').map(Number)));
        else if (!lines.length) lines.push('Enable Hires. fix or upscale an image from the gallery.');
    }
    const text = lines.join('   /   ');
    if (panel.textContent !== text) panel.textContent = text;
}

if (typeof onAfterUiUpdate === 'function') {
    const updateGrids = () => {
        updateMultidiffusionGrid('txt2img');
        updateMultidiffusionGrid('img2img');
    };
    onAfterUiUpdate(updateGrids);
    document.addEventListener('input', e => {
        if (e.target.closest('[id*="_multidiffusion"], #txt2img_width, #txt2img_height, #img2img_width, #img2img_height')) {
            requestAnimationFrame(updateGrids);
        }
    });
}
