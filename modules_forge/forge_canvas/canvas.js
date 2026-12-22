class GradioTextAreaBind {
    constructor(id, className) {
        this.target = document.querySelector(`#${id}.${className} textarea`);
        this.sync_lock = false;
        this.previousValue = "";
    }

    set_value(value) {
        if (this.sync_lock) return;
        this.sync_lock = true;
        this.target.value = value;
        this.previousValue = value;
        const event = new Event("input", {bubbles: true});
        Object.defineProperty(event, "target", {value: this.target});
        this.target.dispatchEvent(event);
        this.previousValue = value;
        this.sync_lock = false;
    }

    listen(callback) {
        setInterval(() => {
            if (this.target.value !== this.previousValue) {
                this.previousValue = this.target.value;
                if (this.sync_lock) return;
                this.sync_lock = true;
                callback(this.target.value);
                this.sync_lock = false;
            }
        }, 100);
    }
}

const HISTORY_LIMIT = 16;

class ForgeCanvas {
    constructor(
        uuid,
        no_upload = false,
        no_scribbles = false,
        contrast_scribbles = false,
        initial_height = 512,
        scribbleColor = "#000000",
        scribbleColorFixed = false,
        scribbleWidth = 20,
        scribbleWidthFixed = false,
        scribbleWidthConsistent = false,
        scribbleAlpha = 100,
        scribbleAlphaFixed = false,
        scribbleSoftness = 0,
        scribbleSoftnessFixed = false,
    ) {
        this.gradio_config = typeof gradio_config !== "undefined" ? gradio_config : window.gradio_config;
        this.uuid = uuid;

        this.no_upload = no_upload;
        this.no_scribbles = no_scribbles;
        this.contrast_scribbles = contrast_scribbles;

        this.img = null;
        this.imgX = 0;
        this.imgY = 0;
        this.orgWidth = 0;
        this.orgHeight = 0;
        this.imgScale = 1.0;
        this.initial_height = initial_height;

        this.dragging = false;
        this.dragged_just_now = false;
        this.drawing = false;
        this.contrast_pattern = null;

        this.scribbleColor = scribbleColor;
        this.scribbleColorFixed = scribbleColorFixed;
        this.scribbleWidth = scribbleWidth;
        this.scribbleWidthFixed = scribbleWidthFixed;
        this.scribbleWidthConsistent = scribbleWidthConsistent;
        this.scribbleAlpha = scribbleAlpha;
        this.scribbleAlphaFixed = scribbleAlphaFixed;
        this.scribbleSoftness = scribbleSoftness;
        this.scribbleSoftnessFixed = scribbleSoftnessFixed;

        this.history = [];
        this.historyIndex = -1;
        this.maximized = false;
        this.originalState = {};
        this.pointerInsideContainer = false;
        this.temp_canvas = document.createElement("canvas");
        this.temp_draw_points = [];
        this.temp_draw_bg = null;

        this._original_alpha = null;
        this._eraserKeyActive = null;
        this._heldKeys = new Set();
        this._tapCandidate = null;
        this._deferredKeyAction = null;
        this._wheelUsedDuringHold = false;
        this._moveKeyHeld = false;
        this._moveUsedDuringHold = false;
        this._lastPointerX = null;
        this._lastPointerY = null;

        this.mounted_canvas = null;
        if (typeof onElementMounted === "function") {
            onElementMounted(`#drawingCanvas_${uuid}, #${uuid} textarea`, () => this.mount());
        }
        this.mount();
    }

    mount() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const background = document.querySelector(`#${this.uuid}.logical_image_background textarea`);
        const foreground = document.querySelector(`#${this.uuid}.logical_image_foreground textarea`);
        if (!canvas || !background || !foreground) return;
        if (canvas === this.mounted_canvas) return;

        this.mounted_canvas = canvas;
        this.background_gradio_bind = new GradioTextAreaBind(this.uuid, "logical_image_background");
        this.foreground_gradio_bind = new GradioTextAreaBind(this.uuid, "logical_image_foreground");
        this.init();
    }

    init() {
        const self = this;

        const container = document.getElementById(`container_${self.uuid}`);
        const imageContainer = document.getElementById(`imageContainer_${self.uuid}`);
        const drawingCanvas = document.getElementById(`drawingCanvas_${self.uuid}`);
        const toolbar = document.getElementById(`toolbar_${self.uuid}`);

        const maxButton = document.getElementById(`maxButton_${self.uuid}`);
        const minButton = document.getElementById(`minButton_${self.uuid}`);
        const uploadButton = document.getElementById(`uploadButton_${self.uuid}`);
        const removeButton = document.getElementById(`removeButton_${self.uuid}`);
        const centerButton = document.getElementById(`centerButton_${self.uuid}`);
        const resetButton = document.getElementById(`resetButton_${self.uuid}`);
        const undoButton = document.getElementById(`undoButton_${self.uuid}`);
        const redoButton = document.getElementById(`redoButton_${self.uuid}`);

        const uploadHint = document.getElementById(`uploadHint_${self.uuid}`);
        const scribbleIndicator = document.getElementById(`scribbleIndicator_${self.uuid}`);

        minButton.style.display = "none";
        this.maximized = false;

        const scribbleColorBlock = document.getElementById(`scribbleColorBlock_${self.uuid}`);
        if (self.scribbleColorFixed) scribbleColorBlock.style.display = "none";
        const scribbleColor = document.getElementById(`scribbleColor_${self.uuid}`);
        scribbleColor.value = self.scribbleColor;

        const scribbleWidthBlock = document.getElementById(`scribbleWidthBlock_${self.uuid}`);
        if (self.scribbleWidthFixed) scribbleWidthBlock.style.display = "none";
        const scribbleWidth = document.getElementById(`scribbleWidth_${self.uuid}`);
        const scribbleWidthLabel = document.getElementById(`widthLabel_${self.uuid}`);
        scribbleWidth.value = self.scribbleWidth;
        scribbleWidthLabel.textContent = `Brush Width (${self.scribbleWidth})`;

        const scribbleAlphaBlock = document.getElementById(`scribbleAlphaBlock_${self.uuid}`);
        if (self.scribbleAlphaFixed) scribbleAlphaBlock.style.display = "none";
        const scribbleAlpha = document.getElementById(`scribbleAlpha_${self.uuid}`);
        const scribbleAlphaLabel = document.getElementById(`alphaLabel_${self.uuid}`);
        scribbleAlpha.value = self.scribbleAlpha;
        scribbleAlphaLabel.textContent = `Brush Opacity (${self.scribbleAlpha})`;

        const scribbleSoftnessBlock = document.getElementById(`scribbleSoftnessBlock_${self.uuid}`);
        if (self.scribbleSoftnessFixed) scribbleSoftnessBlock.style.display = "none";
        const scribbleSoftness = document.getElementById(`scribbleSoftness_${self.uuid}`);
        const scribbleSoftnessLabel = document.getElementById(`softnessLabel_${self.uuid}`);
        scribbleSoftness.value = self.scribbleSoftness;
        scribbleSoftnessLabel.textContent = `Brush Softness (${self.scribbleSoftness})`;

        function getOpts() {
            if (typeof opts !== "undefined" && opts) return opts;
            if (typeof window !== "undefined" && window.opts) return window.opts;
            return {};
        }

        function normalizeWheelSpec(raw, fallback) {
            const val = (raw === undefined || raw === null || String(raw).trim() === "") ? fallback : String(raw).trim();
            const low = val.toLowerCase();
            if (low === "disable" || low === "disabled" || low === "none") return "Disable";
            if (low === "scroll") return "Scroll";
            if (low === "ctrl + scroll" || low === "ctrl+scroll" || low === "ctrl") return "Ctrl + Scroll";
            if (low === "alt + scroll" || low === "alt+scroll" || low === "alt") return "Alt + Scroll";
            if (low === "shift + scroll" || low === "shift+scroll" || low === "shift") return "Shift + Scroll";
            const m = /^([a-z0-9\[\]\-\=])\s*\+\s*scroll$/i.exec(val);
            if (m) return `${m[1].toUpperCase()} + Scroll`;
            return fallback;
        }

        function normalizeKeySpec(raw, fallback) {
            if (raw === undefined || raw === null) raw = fallback;
            const trimmed = String(raw).trim();
            if (trimmed === "") return "Disable";
            const low = trimmed.toLowerCase();
            if (low === "disable" || low === "disabled" || low === "none") return "Disable";
            if (low === "ctrl" || low === "control") return "Ctrl";
            if (low === "alt") return "Alt";
            if (low === "shift") return "Shift";
            if (low === "space" || low === "spacebar") return "Space";
            if (trimmed.length === 1) return trimmed.toLowerCase();
            return fallback === "" ? "Disable" : normalizeKeySpec(fallback, "");
        }

        function displayKeySpec(spec) {
            if (!spec || spec === "Disable") return "";
            if (spec === "Ctrl" || spec === "Alt" || spec === "Shift" || spec === "Space") return spec;
            return spec.toUpperCase();
        }

        function getHotkeys() {
            const o = getOpts();
            return {
                zoom: normalizeWheelSpec(o.forge_canvas_zoom_hotkey, "Scroll"),
                brushWidth: normalizeWheelSpec(o.forge_canvas_brush_size_hotkey, "W + Scroll"),
                opacity: normalizeWheelSpec(o.forge_canvas_opacity_hotkey, "A + Scroll"),
                softness: normalizeWheelSpec(o.forge_canvas_softness_hotkey, "S + Scroll"),
                eraser: normalizeKeySpec(o.forge_canvas_hotkey_eraser, "Shift"),
                center: normalizeKeySpec(o.forge_canvas_hotkey_center, "R"),
                maximize: normalizeKeySpec(o.forge_canvas_hotkey_maximize, "F"),
                move: normalizeKeySpec(o.forge_canvas_hotkey_move, "Disable"),
                color: normalizeKeySpec(o.forge_canvas_hotkey_color, "E"),
                shrinkBrush: normalizeKeySpec(o.forge_canvas_hotkey_shrink_brush, ""),
                growBrush: normalizeKeySpec(o.forge_canvas_hotkey_grow_brush, ""),
            };
        }

        function eventKey(e) {
            if (!e) return "";
            const k = e.key || "";
            if (k === "Control") return "Ctrl";
            if (k === "Alt" || k === "AltGraph") return "Alt";
            if (k === "Shift") return "Shift";
            if (k === " " || e.code === "Space") return "Space";
            if (e.code && /^Key[A-Z]$/.test(e.code)) return e.code.slice(3).toLowerCase();
            if (k.length === 1) return k.toLowerCase();
            return k;
        }

        function isTypingTarget(target) {
            if (!target) return false;
            if (target.isContentEditable) return true;
            const tag = (target.tagName || "").toUpperCase();
            if (tag === "TEXTAREA") return true;
            if (tag === "INPUT") {
                const type = String(target.type || "text").toLowerCase();
                return !["range", "color", "button", "checkbox", "radio", "file", "submit", "reset"].includes(type);
            }
            return false;
        }

        function wheelLetterFor(spec) {
            const m = /^([A-Z0-9\[\]\-\=]) \+ Scroll$/.exec(spec || "");
            return m ? m[1].toLowerCase() : null;
        }

        function getActiveWheelLetters(hk) {
            const letters = new Set();
            if (!self.no_scribbles) {
                if (!self.scribbleWidthFixed) {
                    const l = wheelLetterFor(hk.brushWidth);
                    if (l && self._heldKeys.has(l)) letters.add(l);
                }
                if (!self.scribbleAlphaFixed) {
                    const l = wheelLetterFor(hk.opacity);
                    if (l && self._heldKeys.has(l)) letters.add(l);
                }
                if (!self.scribbleSoftnessFixed) {
                    const l = wheelLetterFor(hk.softness);
                    if (l && self._heldKeys.has(l)) letters.add(l);
                }
            }
            return letters;
        }

        function isConfiguredWheelLetter(key, hk) {
            if (!key || key.length !== 1 || self.no_scribbles) return false;
            if (!self.scribbleWidthFixed && wheelLetterFor(hk.brushWidth) === key) return true;
            if (!self.scribbleAlphaFixed && wheelLetterFor(hk.opacity) === key) return true;
            if (!self.scribbleSoftnessFixed && wheelLetterFor(hk.softness) === key) return true;
            return false;
        }

        function matchesWheelBinding(spec, e, activeWheelLetters) {
            if (!spec || spec === "Disable") return false;
            const letter = wheelLetterFor(spec);
            if (letter) {
                return self._heldKeys.has(letter) && !e.ctrlKey && !e.altKey && !e.metaKey;
            }
            if (spec === "Ctrl + Scroll") {
                return Boolean(e.ctrlKey) && !e.altKey && !e.shiftKey && !e.metaKey && activeWheelLetters.size === 0;
            }
            if (spec === "Alt + Scroll") {
                return Boolean(e.altKey) && !e.ctrlKey && !e.shiftKey && !e.metaKey && activeWheelLetters.size === 0;
            }
            if (spec === "Shift + Scroll") {
                return Boolean(e.shiftKey) && !e.ctrlKey && !e.altKey && !e.metaKey && activeWheelLetters.size === 0;
            }
            if (spec === "Scroll") {
                return !e.ctrlKey && !e.altKey && !e.shiftKey && !e.metaKey && activeWheelLetters.size === 0;
            }
            return false;
        }

        function syncHotkeyTooltips() {
            const hk = getHotkeys();
            if (!self.no_scribbles) {
                const er = displayKeySpec(hk.eraser);
                if (er) toolbar.title = `[${er}] for Eraser`;
                else toolbar.removeAttribute("title");
            }
            const maxK = displayKeySpec(hk.maximize);
            maxButton.title = maxK ? `Maximize [${maxK}]` : "Maximize";
            minButton.title = maxK ? `Minimize [${maxK}]` : "Minimize";
            const centerK = displayKeySpec(hk.center);
            centerButton.title = centerK ? `Center Position [${centerK}]` : "Center Position";
            const colorK = displayKeySpec(hk.color);
            scribbleColorBlock.title = colorK ? `Color Picker [${colorK}]` : "Color Picker";

            const widthHints = [];
            if (hk.brushWidth !== "Disable") widthHints.push(`adjust with [${hk.brushWidth}]`);
            const shrinkK = displayKeySpec(hk.shrinkBrush);
            const growK = displayKeySpec(hk.growBrush);
            if (shrinkK || growK) widthHints.push(`keys [${shrinkK || "-"}/${growK || "-"}]`);
            scribbleWidthBlock.title = widthHints.join("\n");

            const alphaHints = [];
            if (hk.opacity !== "Disable") alphaHints.push(`adjust with [${hk.opacity}]`);
            alphaHints.push("function as eraser if 0");
            scribbleAlphaBlock.title = alphaHints.join("\n");

            scribbleSoftnessBlock.title = hk.softness !== "Disable" ? `adjust with [${hk.softness}]` : "";
        }

        self.syncHotkeyTooltips = syncHotkeyTooltips;

        function restoreEraser() {
            if (self._original_alpha !== null) {
                scribbleAlpha.value = self._original_alpha;
                self._original_alpha = null;
                self._eraserKeyActive = null;
                updateInput(scribbleAlpha);
                scribbleIndicator.style.border = "1px solid";
            }
        }

        function endMoveKeyPan() {
            if (self._moveKeyHeld) {
                self._moveKeyHeld = false;
                self._moveUsedDuringHold = false;
                if (!self.dragging && !self.drawing) {
                    imageContainer.style.cursor = "";
                    drawingCanvas.style.cursor = "";
                }
            }
        }

        function stepBrushWidth(deltaStep) {
            if (self.no_scribbles || self.scribbleWidthFixed) return;
            const nextVal = Math.min(100, Math.max(1, (parseInt(scribbleWidth.value, 10) || 1) + deltaStep));
            scribbleWidth.value = nextVal;
            updateInput(scribbleWidth);
        }

        function fireAction(action) {
            if (action === "center") {
                centerButton.click();
            } else if (action === "maximize") {
                if (maxButton.style.display === "none") minButton.click();
                else maxButton.click();
            } else if (action === "color") {
                if (!self.no_scribbles && !self.scribbleColorFixed) scribbleColor.click();
            }
        }

        syncHotkeyTooltips();
        if (typeof onOptionsChanged === "function") {
            onOptionsChanged(() => syncHotkeyTooltips());
        }

        const indicatorSize = self.scribbleWidth * 4;
        scribbleIndicator.style.width = `${indicatorSize}px`;
        scribbleIndicator.style.height = `${indicatorSize}px`;

        container.style.height = `${self.initial_height}px`;
        drawingCanvas.width = imageContainer.clientWidth;
        drawingCanvas.height = imageContainer.clientHeight;

        const drawContext = drawingCanvas.getContext("2d", {willReadFrequently: true});
        self.drawingCanvas_ = drawingCanvas;

        if (self.no_scribbles) {
            toolbar.querySelector(".forge-toolbar-box-b").style.display = "none";
            toolbar.removeAttribute("title");
            resetButton.style.display = "none";
            undoButton.style.display = "none";
            redoButton.style.display = "none";
        }

        if (self.no_upload) {
            uploadButton.style.display = "none";
            uploadHint.style.display = "none";
        }

        if (self.contrast_scribbles) {
            const size = 10;
            const tempCanvas = self.temp_canvas;
            tempCanvas.width = size * 2;
            tempCanvas.height = size * 2;
            const tempCtx = tempCanvas.getContext("2d");
            tempCtx.fillStyle = "#ffffff";
            tempCtx.fillRect(0, 0, size, size);
            tempCtx.fillRect(size, size, size, size);
            tempCtx.fillStyle = "#000000";
            tempCtx.fillRect(size, 0, size, size);
            tempCtx.fillRect(0, size, size, size);
            self.contrast_pattern = drawContext.createPattern(tempCanvas, "repeat");
            drawingCanvas.style.opacity = "0.5";
        }

        function resetScribble(e, rect) {
            const indicatorSize = self.scribbleWidth * (self.scribbleWidthConsistent ? 1.0 : self.imgScale) * 4;
            scribbleIndicator.style.width = `${indicatorSize}px`;
            scribbleIndicator.style.height = `${indicatorSize}px`;
            scribbleIndicator.style.left = `${e.clientX - rect.left - indicatorSize / 2}px`;
            scribbleIndicator.style.top = `${e.clientY - rect.top - indicatorSize / 2}px`;
        }

        function endStroke() {
            if (!self.drawing) return;
            self.drawing = false;
            drawingCanvas.style.cursor = "";
            scribbleIndicator.style.display = "none";
            self.saveState();
        }

        const resizeObserver = new ResizeObserver(() => {
            if (!container.isConnected) {
                resizeObserver.disconnect();
                return;
            }
            self.adjustInitialPositionAndScale();
            self.drawImage();
        });
        resizeObserver.observe(container);

        document.getElementById(`imageInput_${self.uuid}`).addEventListener("change", (e) => {
            self.handleFileUpload(e.target.files[0]);
        });

        uploadButton.addEventListener("click", () => {
            if (self.no_upload) return;
            document.getElementById(`imageInput_${self.uuid}`).click();
        });

        removeButton.addEventListener("click", () => {
            self.resetImage();
            self.removeImage();
        });

        centerButton.addEventListener("click", () => {
            self.adjustInitialPositionAndScale();
            self.drawImage();
        });

        resetButton.addEventListener("click", () => {
            self.resetImage();
        });

        undoButton.addEventListener("click", () => {
            self.undo();
        });

        redoButton.addEventListener("click", () => {
            self.redo();
        });

        scribbleColor.addEventListener("input", (e) => {
            self.scribbleColor = e.target.value;
            scribbleIndicator.style.borderColor = self.scribbleColor;
        });

        scribbleWidth.addEventListener("input", (e) => {
            self.scribbleWidth = e.target.value;
            scribbleWidthLabel.textContent = `Brush Width (${self.scribbleWidth})`;
            const indicatorSize = self.scribbleWidth * (self.scribbleWidthConsistent ? 1.0 : self.imgScale) * 4;
            scribbleIndicator.style.width = `${indicatorSize}px`;
            scribbleIndicator.style.height = `${indicatorSize}px`;
        });

        scribbleAlpha.addEventListener("input", (e) => {
            self.scribbleAlpha = e.target.value;
            scribbleAlphaLabel.textContent = `Brush Opacity (${self.scribbleAlpha})`;
        });

        scribbleSoftness.addEventListener("input", (e) => {
            self.scribbleSoftness = e.target.value;
            scribbleSoftnessLabel.textContent = `Brush Softness (${self.scribbleSoftness})`;
        });

        drawingCanvas.addEventListener("pointerdown", (e) => {
            if (!self.img || e.button !== 0 || self.no_scribbles || self._moveKeyHeld) return;
            self._tapCandidate = null;
            e.preventDefault();
            drawingCanvas.setPointerCapture(e.pointerId);
            self.drawing = true;
            drawingCanvas.style.cursor = "crosshair";
            scribbleIndicator.style.display = "none";
            self.temp_draw_points = [];
            self.temp_draw_bg = drawContext.getImageData(0, 0, drawingCanvas.width, drawingCanvas.height);
            self.handleDraw(e);
        });

        drawingCanvas.addEventListener("pointermove", (e) => {
            if (self.drawing) self.handleDraw(e);
            if (self.img && !self.drawing && !self.dragging && !self._moveKeyHeld && !self.no_scribbles) {
                const rect = container.getBoundingClientRect();
                resetScribble(e, rect);
                scribbleIndicator.style.display = "inline-block";
            }
        });

        toolbar.addEventListener("pointerdown", (e) => {
            e.stopPropagation();
        });

        drawingCanvas.addEventListener("pointerup", (e) => {
            if (drawingCanvas.hasPointerCapture(e.pointerId)) drawingCanvas.releasePointerCapture(e.pointerId);
            endStroke();
        });

        drawingCanvas.addEventListener("pointercancel", (e) => {
            if (drawingCanvas.hasPointerCapture(e.pointerId)) drawingCanvas.releasePointerCapture(e.pointerId);
            endStroke();
        });

        drawingCanvas.addEventListener("pointerout", (e) => {
            scribbleIndicator.style.display = "none";
            if (!drawingCanvas.hasPointerCapture(e.pointerId)) return;
            endStroke();
        });

        container.addEventListener("pointerdown", (e) => {
            self._tapCandidate = null;
            const rect = container.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            if (e.button === 2 && self.isInsideImage(x, y)) {
                self.dragging = true;
                self.offsetX = x - self.imgX;
                self.offsetY = y - self.imgY;
                imageContainer.style.cursor = "grabbing";
                drawingCanvas.style.cursor = "grabbing";
                scribbleIndicator.style.display = "none";
            } else if (e.button === 0 && !self.img && !self.no_upload) {
                document.getElementById(`imageInput_${self.uuid}`).click();
            }
        });

        container.addEventListener("pointermove", (e) => {
            const rect = container.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            if (self.dragging) {
                self.imgX = x - self.offsetX;
                self.imgY = y - self.offsetY;
                self.drawImage();
                self.dragged_just_now = true;
            } else if (self._moveKeyHeld && self.img && !self.drawing) {
                if (self._lastPointerX !== null && self._lastPointerY !== null) {
                    const dx = x - self._lastPointerX;
                    const dy = y - self._lastPointerY;
                    if (dx !== 0 || dy !== 0) {
                        self.imgX += dx;
                        self.imgY += dy;
                        self.drawImage();
                        self._moveUsedDuringHold = true;
                    }
                }
            }
            self._lastPointerX = x;
            self._lastPointerY = y;
        });

        container.addEventListener("pointerup", (e) => {
            if (self.dragging) self.handleDragEnd(e, false);
        });

        container.addEventListener("pointerout", (e) => {
            if (self.dragging) self.handleDragEnd(e, true);
        });

        container.addEventListener("wheel", (e) => {
            if (!self.img) return;
            const rawDelta = e.deltaY !== 0 ? e.deltaY : e.deltaX;
            if (!rawDelta) return;

            const hk = getHotkeys();
            const activeWheelLetters = getActiveWheelLetters(hk);
            const rect = container.getBoundingClientRect();
            const stepSign = Math.sign(rawDelta);
            let handled = false;
            let didNonZoom = false;

            if (!self.no_scribbles && !self.scribbleWidthFixed && matchesWheelBinding(hk.brushWidth, e, activeWheelLetters)) {
                const nextVal = Math.min(100, Math.max(1, (parseInt(scribbleWidth.value, 10) || 1) - stepSign * 3));
                scribbleWidth.value = nextVal;
                updateInput(scribbleWidth);
                resetScribble(e, rect);
                if (!self.drawing && !self.dragging && !self._moveKeyHeld) {
                    scribbleIndicator.style.display = "inline-block";
                }
                handled = true;
                didNonZoom = true;
            }

            if (!self.no_scribbles && !self.scribbleAlphaFixed && matchesWheelBinding(hk.opacity, e, activeWheelLetters)) {
                const nextVal = Math.min(100, Math.max(0, (parseInt(scribbleAlpha.value, 10) || 0) - stepSign * 5));
                scribbleAlpha.value = nextVal;
                updateInput(scribbleAlpha);
                handled = true;
                didNonZoom = true;
            }

            if (!self.no_scribbles && !self.scribbleSoftnessFixed && matchesWheelBinding(hk.softness, e, activeWheelLetters)) {
                const nextVal = Math.min(100, Math.max(0, (parseInt(scribbleSoftness.value, 10) || 0) - stepSign * 5));
                scribbleSoftness.value = nextVal;
                updateInput(scribbleSoftness);
                handled = true;
                didNonZoom = true;
            }

            if (!didNonZoom && matchesWheelBinding(hk.zoom, e, activeWheelLetters)) {
                const delta = rawDelta * -0.001;
                const x = e.clientX - rect.left;
                const y = e.clientY - rect.top;
                const oldScale = self.imgScale;
                self.imgScale += delta;
                self.imgScale = Math.max(0.1, self.imgScale);
                const newScale = self.imgScale / oldScale;
                self.imgX = x - (x - self.imgX) * newScale;
                self.imgY = y - (y - self.imgY) * newScale;
                self.drawImage();
                resetScribble(e, rect);
                handled = true;
            }

            if (handled) {
                e.preventDefault();
                self._wheelUsedDuringHold = true;
                self._tapCandidate = null;
            }
        }, {passive: false});

        container.addEventListener("contextmenu", (e) => {
            e.preventDefault();
            self.dragged_just_now = false;
            return false;
        });

        container.addEventListener("dragleave", () => {
            toolbar.style.opacity = "0";
            imageContainer.style.cursor = "";
            drawingCanvas.style.cursor = "";
            container.style.cursor = "";
            scribbleIndicator.style.display = "none";
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        for (const e of ["dragenter", "dragover", "dragleave", "drop"]) {
            container.addEventListener(e, preventDefaults, false);
        }

        container.addEventListener("dragenter", () => {
            imageContainer.style.cursor = "copy";
            drawingCanvas.style.cursor = "copy";
        });

        container.addEventListener("dragleave", () => {
            imageContainer.style.cursor = "";
            drawingCanvas.style.cursor = "";
        });

        container.addEventListener("drop", (e) => {
            imageContainer.style.cursor = "";
            drawingCanvas.style.cursor = "";
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) self.handleFileUpload(files[0]);
        });

        container.addEventListener("pointerenter", () => {
            self.pointerInsideContainer = true;
            syncHotkeyTooltips();
            toolbar.style.opacity = "1";
            if (!self.img && !self.no_upload) container.style.cursor = "pointer";
        });

        container.addEventListener("pointerleave", () => {
            self.pointerInsideContainer = false;
            self._lastPointerX = null;
            self._lastPointerY = null;
            toolbar.style.opacity = "0";
            endMoveKeyPan();
        });

        document.addEventListener("paste", (e) => {
            if (self.pointerInsideContainer) self.handlePaste(e);
        });

        document.addEventListener("keydown", (e) => {
            if (!self.pointerInsideContainer) return;
            if (isTypingTarget(e.target)) return;

            const hk = getHotkeys();
            const key = eventKey(e);
            if (!key) return;

            const isModifier = key === "Shift" || key === "Ctrl" || key === "Alt";
            if (!isModifier) {
                self._tapCandidate = null;
            }

            // Ctrl+Z / Ctrl+Y / Ctrl+X always stay active when not combined with Alt/Shift
            if (e.ctrlKey && !e.altKey && !e.shiftKey && !e.metaKey) {
                if (key === "z") {
                    e.preventDefault();
                    self.undo();
                    return;
                }
                if (key === "y") {
                    e.preventDefault();
                    self.redo();
                    return;
                }
                if (key === "x") {
                    e.preventDefault();
                    self.resetImage();
                    return;
                }
            }

            // Hold key for eraser (Shift / Alt / Ctrl)
            if (!self.no_scribbles && hk.eraser !== "Disable" && key === hk.eraser) {
                e.preventDefault();
                if (self._original_alpha === null) {
                    self._original_alpha = scribbleAlpha.value;
                    self._eraserKeyActive = hk.eraser;
                    scribbleAlpha.value = 0.0;
                    updateInput(scribbleAlpha);
                    scribbleIndicator.style.border = "2px dotted";
                }
            }

            // Modifier-tap actions (e.g. Alt for Center Position or Maximize)
            if (isModifier && (key === hk.center || key === hk.maximize)) {
                const onlyThisMod =
                    (key === "Alt" && !e.ctrlKey && !e.shiftKey && !e.metaKey) ||
                    (key === "Ctrl" && !e.altKey && !e.shiftKey && !e.metaKey) ||
                    (key === "Shift" && !e.ctrlKey && !e.altKey && !e.metaKey);
                if (onlyThisMod && !e.repeat) {
                    if (key === "Alt") e.preventDefault();
                    self._tapCandidate = key;
                    self._wheelUsedDuringHold = false;
                } else if (!onlyThisMod) {
                    self._tapCandidate = null;
                }
                return;
            }

            if (isModifier) {
                self._tapCandidate = null;
                return;
            }

            if (e.ctrlKey || e.altKey || e.metaKey) return;

            const isWheelLetter = isConfiguredWheelLetter(key, hk);
            const isMoveKey = hk.move !== "Disable" && key === hk.move;

            if (isWheelLetter) {
                if (!self._heldKeys.has(key)) self._wheelUsedDuringHold = false;
                self._heldKeys.add(key);
            }

            if (isMoveKey && self.img) {
                e.preventDefault();
                if (!self._moveKeyHeld) {
                    self._moveKeyHeld = true;
                    self._moveUsedDuringHold = false;
                    imageContainer.style.cursor = "grabbing";
                    drawingCanvas.style.cursor = "grabbing";
                    scribbleIndicator.style.display = "none";
                }
            }

            const matchedAction =
                key === hk.center ? "center" :
                key === hk.maximize ? "maximize" :
                key === hk.color ? "color" :
                null;

            if (matchedAction) {
                e.preventDefault();
                if (isWheelLetter || isMoveKey) {
                    if (!e.repeat) self._deferredKeyAction = {key, action: matchedAction};
                } else if (!e.repeat) {
                    fireAction(matchedAction);
                }
                return;
            }

            if (hk.shrinkBrush !== "Disable" && key === hk.shrinkBrush) {
                e.preventDefault();
                if (isWheelLetter) {
                    if (!e.repeat) self._deferredKeyAction = {key, action: "shrinkBrush"};
                } else {
                    stepBrushWidth(-3);
                }
                return;
            }

            if (hk.growBrush !== "Disable" && key === hk.growBrush) {
                e.preventDefault();
                if (isWheelLetter) {
                    if (!e.repeat) self._deferredKeyAction = {key, action: "growBrush"};
                } else {
                    stepBrushWidth(3);
                }
            }
        });

        document.addEventListener("keyup", (e) => {
            const hk = getHotkeys();
            const key = eventKey(e);

            if (key && self._heldKeys.has(key)) {
                self._heldKeys.delete(key);
            }

            if (self._eraserKeyActive && key === self._eraserKeyActive) {
                restoreEraser();
            }

            if (self._tapCandidate && key === self._tapCandidate) {
                const candidate = self._tapCandidate;
                self._tapCandidate = null;
                if (self.pointerInsideContainer && !self._wheelUsedDuringHold) {
                    if (candidate === "Alt") e.preventDefault();
                    if (candidate === hk.center) fireAction("center");
                    else if (candidate === hk.maximize) fireAction("maximize");
                }
            } else if (key === "Alt" && self._wheelUsedDuringHold) {
                e.preventDefault();
            }

            if (self._deferredKeyAction && key === self._deferredKeyAction.key) {
                const pending = self._deferredKeyAction;
                self._deferredKeyAction = null;
                if (self.pointerInsideContainer && !self._wheelUsedDuringHold && !self._moveUsedDuringHold) {
                    if (pending.action === "shrinkBrush") stepBrushWidth(-3);
                    else if (pending.action === "growBrush") stepBrushWidth(3);
                    else fireAction(pending.action);
                }
            }

            if (hk.move !== "Disable" && key === hk.move) {
                endMoveKeyPan();
            }

            if (self._heldKeys.size === 0 && !self._moveKeyHeld) {
                self._wheelUsedDuringHold = false;
            }
        });

        if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
            window.addEventListener("blur", () => {
                self._heldKeys.clear();
                self._tapCandidate = null;
                self._deferredKeyAction = null;
                self._wheelUsedDuringHold = false;
                restoreEraser();
                endMoveKeyPan();
            });
        }

        maxButton.addEventListener("click", () => {
            self.maximize();
        });

        minButton.addEventListener("click", () => {
            self.minimize();
        });

        self.updateUndoRedoButtons();

        self.background_gradio_bind.listen((value) => {
            self.loadImage(value);
        });

        self.foreground_gradio_bind.listen((value) => {
            self.loadDrawing(value);
        });
    }

    handleDraw(e) {
        const canvas = this.drawingCanvas_;
        const ctx = canvas.getContext("2d");
        const rect = canvas.getBoundingClientRect();
        const x = (e.clientX - rect.left) / this.imgScale;
        const y = (e.clientY - rect.top) / this.imgScale;

        this.temp_draw_points.push([x, y]);
        ctx.putImageData(this.temp_draw_bg, 0, 0);
        ctx.beginPath();
        ctx.moveTo(this.temp_draw_points[0][0], this.temp_draw_points[0][1]);
        if (this.temp_draw_points.length === 1) ctx.arc(x, y, 1, 0, Math.PI * 2);

        for (let i = 1; i < this.temp_draw_points.length; i++) {
            ctx.lineTo(this.temp_draw_points[i][0], this.temp_draw_points[i][1]);
        }

        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.lineWidth = (this.scribbleWidth / (this.scribbleWidthConsistent ? this.imgScale : 1.0)) * 4;

        if (this.scribbleAlpha <= 0) {
            ctx.globalCompositeOperation = "destination-out";
            ctx.globalAlpha = 1.0;
            ctx.stroke();
            return;
        }

        ctx.globalCompositeOperation = "source-over";

        if (this.contrast_scribbles) {
            ctx.strokeStyle = this.contrast_pattern;
            ctx.stroke();
            return;
        }

        ctx.strokeStyle = this.scribbleColor;

        canvas.style.opacity = 1.0;
        let drawingAlpha = this.scribbleAlpha;

        if (this.scribbleAlphaFixed) {
            canvas.style.opacity = this.scribbleAlpha / 100.0;
            drawingAlpha = 100.0;
        }

        if (this.scribbleSoftness <= 0) {
            ctx.globalCompositeOperation = "source-over";
            ctx.globalAlpha = drawingAlpha / 100.0;
            ctx.stroke();
            return;
        }

        const innerWidth = ctx.lineWidth * (1 - this.scribbleSoftness / 96);
        const outerWidth = ctx.lineWidth * (1 + this.scribbleSoftness / 96);
        const steps = Math.round(5 + this.scribbleSoftness / 5);
        const stepWidth = (outerWidth - innerWidth) / (steps - 1);

        ctx.globalAlpha = 1.0 - Math.pow(1.0 - Math.min(drawingAlpha / 100, 0.95), 1.0 / steps);

        for (let i = 0; i < steps; i++) {
            ctx.lineWidth = innerWidth + stepWidth * i;
            ctx.stroke();
        }
    }

    handleFileUpload(file) {
        if (file && !this.no_upload) {
            const reader = new FileReader();
            reader.onload = (e) => {
                this.loadImage(e.target.result, true);
            };
            reader.readAsDataURL(file);
        }
    }

    handlePaste(e) {
        const items = e.clipboardData.items;
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (item.type.indexOf("image") !== -1) {
                const file = item.getAsFile();
                this.handleFileUpload(file);
                break;
            }
        }
    }

    loadImage(base64, fromUpload = false) {
        if (!this.gradio_config || !this.gradio_config.version || parseInt(this.gradio_config.version, 10) < 4) {
            return;
        }

        const image = new Image();
        image.onload = () => {
            this.img = base64;
            this.orgWidth = image.width;
            this.orgHeight = image.height;
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            if (canvas.width !== image.width || canvas.height !== image.height) {
                canvas.width = image.width;
                canvas.height = image.height;
            }
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.updateBackgroundImageData();
            this.saveState();
            this.updateUndoRedoButtons();
            document.getElementById(`imageInput_${this.uuid}`).value = null;
            document.getElementById(`uploadHint_${this.uuid}`).style.display = "none";

            // Only a direct file, drop or paste can resize img2img. Replaying a
            // Gradio background (Send to, PNG Info) must keep its own dimensions.
            if (fromUpload && typeof opts !== "undefined" && opts.img2img_autosize && canvas.closest("#mode_img2img") && canvas.getClientRects().length) {
                const detect = document.getElementById("img2img_detect_image_size_btn");
                if (detect?.getClientRects().length) detect.click();
            }
        };

        if (base64) {
            image.src = base64;
        } else {
            this.img = null;
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            if (!canvas) return;
            canvas.width = 1;
            canvas.height = 1;
            this.adjustInitialPositionAndScale();
            this.drawImage();
            this.saveState();
            this.updateUndoRedoButtons();
        }
    }

    loadDrawing(base64) {
        const image = new Image();
        image.onload = () => {
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            if (!canvas) return;
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(image, 0, 0);
            this.saveState();
        };
        if (base64) {
            image.src = base64;
        } else {
            const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
            if (!canvas) return;
            const ctx = canvas.getContext("2d");
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            this.saveState();
        }
    }

    isInsideImage(x, y) {
        const scaledWidth = this.orgWidth * this.imgScale;
        const scaledHeight = this.orgHeight * this.imgScale;
        return x > this.imgX && x < this.imgX + scaledWidth && y > this.imgY && y < this.imgY + scaledHeight;
    }

    drawImage() {
        const image = document.getElementById(`image_${this.uuid}`);
        const drawingCanvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        if (this.img) {
            const scaledWidth = this.orgWidth * this.imgScale;
            const scaledHeight = this.orgHeight * this.imgScale;
            image.src = this.img;
            image.style.width = `${scaledWidth}px`;
            image.style.height = `${scaledHeight}px`;
            image.style.left = `${this.imgX}px`;
            image.style.top = `${this.imgY}px`;
            image.style.display = "block";
            drawingCanvas.style.width = `${scaledWidth}px`;
            drawingCanvas.style.height = `${scaledHeight}px`;
            drawingCanvas.style.left = `${this.imgX}px`;
            drawingCanvas.style.top = `${this.imgY}px`;
        } else {
            image.src = "";
            image.style.display = "none";
        }
    }

    adjustInitialPositionAndScale() {
        const container = document.getElementById(`container_${this.uuid}`);
        const containerWidth = container.clientWidth - 20;
        const containerHeight = container.clientHeight - 20;
        const scaleX = containerWidth / this.orgWidth;
        const scaleY = containerHeight / this.orgHeight;
        this.imgScale = Math.min(scaleX, scaleY);
        const scaledWidth = this.orgWidth * this.imgScale;
        const scaledHeight = this.orgHeight * this.imgScale;
        this.imgX = (container.clientWidth - scaledWidth) / 2;
        this.imgY = (container.clientHeight - scaledHeight) / 2;
    }

    resetImage() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        this.adjustInitialPositionAndScale();
        this.drawImage();
        this.saveState();
    }

    removeImage() {
        this.img = null;
        const image = document.getElementById(`image_${this.uuid}`);
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        image.src = "";
        image.style.width = "0";
        image.style.height = "0";
        this.saveState();
        this.updateBackgroundImageData();
        if (!this.no_upload) {
            document.getElementById(`uploadHint_${this.uuid}`).style.display = "inline-block";
        }
        this.loadImage(null);
    }

    saveState() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        this.history = this.history.slice(0, this.historyIndex + 1);
        this.history.push(imageData);
        this.historyIndex++;
        if (this.history.length > HISTORY_LIMIT) {
            this.history.shift();
            this.historyIndex--;
        }
        this.updateUndoRedoButtons();
        this.updateDrawingData();
    }

    undo() {
        if (this.historyIndex > 0) {
            this.historyIndex--;
            this.restoreState();
            this.updateUndoRedoButtons();
        }
    }

    redo() {
        if (this.historyIndex < this.history.length - 1) {
            this.historyIndex++;
            this.restoreState();
            this.updateUndoRedoButtons();
        }
    }

    restoreState() {
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const ctx = canvas.getContext("2d");
        const imageData = this.history[this.historyIndex];
        ctx.putImageData(imageData, 0, 0);
        this.updateDrawingData();
    }

    updateUndoRedoButtons() {
        const undoButton = document.getElementById(`undoButton_${this.uuid}`);
        const redoButton = document.getElementById(`redoButton_${this.uuid}`);
        undoButton.disabled = this.historyIndex <= 0;
        redoButton.disabled = this.historyIndex >= this.history.length - 1;
        undoButton.style.opacity = undoButton.disabled ? "0.5" : "1";
        redoButton.style.opacity = redoButton.disabled ? "0.5" : "1";
    }

    updateBackgroundImageData() {
        if (!this.img) {
            this.background_gradio_bind.set_value("");
            return;
        }
        const image = document.getElementById(`image_${this.uuid}`);
        const tempCanvas = this.temp_canvas;
        const tempCtx = tempCanvas.getContext("2d");
        tempCanvas.width = this.orgWidth;
        tempCanvas.height = this.orgHeight;
        tempCtx.drawImage(image, 0, 0, this.orgWidth, this.orgHeight);
        const dataUrl = tempCanvas.toDataURL("image/png");
        this.background_gradio_bind.set_value(dataUrl);
    }

    updateDrawingData() {
        if (!this.img) {
            this.foreground_gradio_bind.set_value("");
            return;
        }
        const canvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        const dataUrl = canvas.toDataURL("image/png");
        this.foreground_gradio_bind.set_value(dataUrl);
    }

    maximize() {
        if (this.maximized) return;
        const container = document.getElementById(`container_${this.uuid}`);
        const maxButton = document.getElementById(`maxButton_${this.uuid}`);
        const minButton = document.getElementById(`minButton_${this.uuid}`);

        this.originalState = {
            width: container.style.width,
            height: container.style.height,
            top: container.style.top,
            left: container.style.left,
            position: container.style.position,
            zIndex: container.style.zIndex,
        };

        container.classList.add("forge-canvas-maximized");
        container.style.width = "100vw";
        container.style.height = "100vh";
        container.style.top = "0";
        container.style.left = "0";
        container.style.position = "fixed";
        container.style.zIndex = "1000";
        maxButton.style.display = "none";
        minButton.style.display = "inline-block";
        this.maximized = true;
    }

    minimize() {
        if (!this.maximized) return;
        const container = document.getElementById(`container_${this.uuid}`);
        const maxButton = document.getElementById(`maxButton_${this.uuid}`);
        const minButton = document.getElementById(`minButton_${this.uuid}`);

        container.classList.remove("forge-canvas-maximized");
        container.style.width = this.originalState.width;
        container.style.height = this.originalState.height;
        container.style.top = this.originalState.top;
        container.style.left = this.originalState.left;
        container.style.position = this.originalState.position;
        container.style.zIndex = this.originalState.zIndex;
        maxButton.style.display = "inline-block";
        minButton.style.display = "none";
        this.maximized = false;
    }

    handleDragEnd(e, isPointerOut) {
        const image = document.getElementById(`image_${this.uuid}`);
        const drawingCanvas = document.getElementById(`drawingCanvas_${this.uuid}`);
        this.dragging = false;
        image.style.cursor = "grab";
        drawingCanvas.style.cursor = "grab";
    }
}

const True = true;
const False = false;
