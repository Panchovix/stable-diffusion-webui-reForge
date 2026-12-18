/**
 * Give a badge on ControlNet Accordion indicating total number of active
 * units.
 * Make active unit's tab name green.
 * Append control type to tab name.
 * Disable resize mode selection when A1111 img2img input is used.
 */
(function () {
    const cnetAllAccordions = new Set();
    const cnetInitializedTabs = new WeakMap();

    function hasControlNetMutation(mutations) {
        if (!Array.isArray(mutations)) return true;
        for (const record of mutations) {
            if (record.target && record.target.nodeType === 1 && record.target.closest && record.target.closest('#controlnet, .cnet-unit-enabled-accordion')) {
                return true;
            }
            if (!record.addedNodes) continue;
            for (const n of record.addedNodes) {
                if (n.nodeType !== 1) continue;
                if (
                    n.id === 'controlnet' ||
                    (n.classList && (
                        n.classList.contains('cnet-modal-open') ||
                        n.classList.contains('cnet-modal-close') ||
                        n.classList.contains('cnet-input-image-group') ||
                        n.classList.contains('cnet-unit-enabled-accordion') ||
                        n.classList.contains('input-accordion-checkbox')
                    )) ||
                    (n.closest && n.closest('#controlnet, .cnet-unit-enabled-accordion')) ||
                    (n.querySelector && n.querySelector('#controlnet, .cnet-modal-open, .cnet-modal-close, .cnet-unit-enabled-accordion, .input-accordion-checkbox'))
                ) {
                    return true;
                }
            }
        }
        return false;
    }

    function updateControlNetActiveUnits(mutations) {
        if (!hasControlNetMutation(mutations)) return;
        // The image of a ForgeCanvas, or null while the canvas holds none
        function canvasImageSrc(img) {
            return img && img.getAttribute('src') ? img.src : null;
        }

        function childIndex(element) {
            // Get all child nodes of the parent
            let children = Array.from(element.parentNode.childNodes);

            // Filter out non-element nodes (like text nodes and comments)
            children = children.filter(child => child.nodeType === Node.ELEMENT_NODE);

            return children.indexOf(element);
        }

        function imageInputDisabledAlert() {
            alert('Inpaint control type must use a1111 input in img2img mode.');
        }

        class ControlNetUnitTab {
            constructor(tab, accordion) {
                this.tab = tab;
                this.tabOpen = false; // Whether the tab is open.
                this.accordion = accordion;
                this.isImg2Img = Boolean((tab.querySelector('.cnet-mask-upload')?.id || accordion.closest('#img2img_controlnet')?.id || '').includes('img2img'));

                this.enabledAccordionCheckbox = tab.querySelector('.input-accordion-checkbox');
                this.enabledCheckbox = null;
                this.inputImage = null;
                this.inputImageContainer = null;
                this.generatedImageGroup = null;
                this.maskImageGroup = null;
                this.inputImageGroup = null;
                this.controlTypeRadios = [];
                this.resizeModeRadios = [];
                this.runPreprocessorButton = null;
                this._boundElements = new WeakSet();

                this.tabs = tab.parentNode;
                this.tabIndex = childIndex(tab);

                this.attachHeaderCheckboxListener();
                this.bindInnerControls();
                this.attachA1111SendInfoObserver();
                this.attachAccordionStateObserver();
                this.updateActiveState();
                this.updateActiveUnitCount();
            }

            bindInnerControls() {
                this.enabledCheckbox = this.tab.querySelector('.cnet-unit-enabled input');
                this.inputImage = this.tab.querySelector('.cnet-input-image-group .cnet-image input[type="file"]');
                this.inputImageContainer = this.tab.querySelector('.cnet-input-image-group .cnet-image');
                this.generatedImageGroup = this.tab.querySelector('.cnet-generated-image-group');
                this.maskImageGroup = this.tab.querySelector('.cnet-mask-image-group');
                this.inputImageGroup = this.tab.querySelector('.cnet-input-image-group');
                this.controlTypeRadios = this.tab.querySelectorAll('.controlnet_control_type_filter_group input[type="radio"]');
                this.resizeModeRadios = this.tab.querySelectorAll('.controlnet_resize_mode_radio input[type="radio"]');
                this.runPreprocessorButton = this.tab.querySelector('.cnet-run-preprocessor');

                this.attachEnabledButtonListener();
                this.attachControlTypeRadioListener();
                this.attachImageUploadListener();
                this.attachImageStateChangeObserver();
                this.attachPresetDropdownObserver();
            }

            attachHeaderCheckboxListener() {
                if (!this.enabledAccordionCheckbox || this._boundElements.has(this.enabledAccordionCheckbox)) return;
                this._boundElements.add(this.enabledAccordionCheckbox);
                const onHeaderToggle = () => {
                    this.updateActiveState();
                    this.updateActiveUnitCount();
                };
                this.enabledAccordionCheckbox.addEventListener('change', onHeaderToggle);
                this.enabledAccordionCheckbox.addEventListener('input', onHeaderToggle);
                this.enabledAccordionCheckbox.addEventListener('input-accordion-sync', onHeaderToggle);
            }
            /**
             * Get the span that has text "Unit {X}".
             */
            getUnitHeaderTextElement() {
                return this.tab.querySelector(':scope > .label-wrap > span') || this.tab.querySelector('.label-wrap > span');
            }

            getActiveControlType() {
                for (let radio of this.controlTypeRadios) {
                    if (radio.checked) {
                        return radio.value;
                    }
                }
                return undefined;
            }

            isUnitEnabled() {
                if (this.enabledAccordionCheckbox) return Boolean(this.enabledAccordionCheckbox.checked);
                if (this.enabledCheckbox) return Boolean(this.enabledCheckbox.checked);
                return false;
            }

            updateActiveState() {
                const unitHeader = this.getUnitHeaderTextElement();
                if (!unitHeader) return;

                if (this.isUnitEnabled()) {
                    unitHeader.classList.add('cnet-unit-active');
                } else {
                    unitHeader.classList.remove('cnet-unit-active');
                }
            }

            updateActiveUnitCount() {
                function getActiveUnitCount(checkboxes) {
                    let activeUnitCount = 0;
                    for (const checkbox of checkboxes) {
                        if (checkbox.checked)
                            activeUnitCount++;
                    }
                    return activeUnitCount;
                }

                let checkboxes = this.accordion.querySelectorAll('.input-accordion .input-accordion-checkbox');
                if (!checkboxes.length) {
                    checkboxes = this.accordion.querySelectorAll('.cnet-unit-enabled input');
                }
                const span = this.accordion.querySelector(':scope > .label-wrap > span');
                if (!span) return;

                // Remove existing badge without touching sibling nodes.
                span.querySelectorAll('.cnet-badge').forEach(el => el.remove());

                // Add new badge if necessary.
                const activeUnitCount = getActiveUnitCount(checkboxes);
                if (activeUnitCount > 0) {
                    const div = document.createElement('div');
                    div.classList.add('cnet-badge');
                    div.classList.add('primary');
                    div.innerHTML = `${activeUnitCount} unit${activeUnitCount > 1 ? 's' : ''}`;
                    span.appendChild(div);
                }
            }

            /**
             * Add the active control type to tab displayed text.
             */
            updateActiveControlType() {
                const unitHeader = this.getUnitHeaderTextElement();
                if (!unitHeader) return;

                // Remove the control if exists
                const controlTypeSuffix = unitHeader.querySelector('.control-type-suffix');
                if (controlTypeSuffix) controlTypeSuffix.remove();

                // Add new suffix.
                const controlType = this.getActiveControlType();
                if (controlType === 'All') return;

                const span = document.createElement('span');
                span.innerHTML = `[${controlType}]`;
                span.classList.add('control-type-suffix');
                unitHeader.appendChild(span);
            }
            getInputImageSrc() {
                return canvasImageSrc(this.inputImageGroup?.querySelector('.cnet-image img.forge-image'));
            }
            getPreprocessorPreviewImageSrc() {
                return canvasImageSrc(this.generatedImageGroup?.querySelector('.cnet-image img.forge-image'));
            }
            getMaskImageSrc() {
                function isEmptyCanvas(canvas) {
                    if (!canvas || !canvas.width || !canvas.height) return true;
                    const ctx = canvas.getContext('2d');
                    // Get the image data
                    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
                    const data = imageData.data; // This is a Uint8ClampedArray
                    // Check each pixel
                    let isPureBlack = true;
                    for (let i = 0; i < data.length; i += 4) {
                        if (data[i] !== 0 || data[i + 1] !== 0 || data[i + 2] !== 0) { // Check RGB values
                            isPureBlack = false;
                            break;
                        }
                    }
                    return isPureBlack;
                }
                const maskImg = canvasImageSrc(this.maskImageGroup?.querySelector('.cnet-mask-image img.forge-image'));
                // Hand-drawn mask on mask upload.
                const handDrawnMaskCanvas = this.maskImageGroup?.querySelector('.cnet-mask-image canvas.forge-drawing-canvas');
                // Hand-drawn mask on input image upload.
                const inputImageHandDrawnMaskCanvas = this.inputImageGroup?.querySelector('.cnet-image canvas.forge-drawing-canvas');
                if (!isEmptyCanvas(handDrawnMaskCanvas)) {
                    return handDrawnMaskCanvas.toDataURL();
                } else if (maskImg) {
                    return maskImg;
                } else if (!isEmptyCanvas(inputImageHandDrawnMaskCanvas)) {
                    return inputImageHandDrawnMaskCanvas.toDataURL();
                } else {
                    return null;
                }
            }
            setThumbnail(imgSrc, maskSrc) {
                if (!imgSrc) return;
                const unitHeader = this.getUnitHeaderTextElement();
                if (!unitHeader) return;
                const img = document.createElement('img');
                img.src = imgSrc;
                img.classList.add('cnet-thumbnail');
                unitHeader.appendChild(img);

                if (maskSrc) {
                    const mask = document.createElement('img');
                    mask.src = maskSrc;
                    mask.classList.add('cnet-thumbnail');
                    unitHeader.appendChild(mask);
                }
            }
            removeThumbnail() {
                const unitHeader = this.getUnitHeaderTextElement();
                if (!unitHeader) return;
                const imgs = unitHeader.querySelectorAll('.cnet-thumbnail');
                for (const img of imgs) {
                    img.remove();
                }
            }
            /**
             * When the accordion is folded, display a thumbnail of input image
             * and mask on the accordion header.
             */
            updateInputImageThumbnail() {
                if (!opts.controlnet_input_thumbnail) return;
                if (this.tabOpen) {
                    this.removeThumbnail();
                } else {
                    this.setThumbnail(this.getInputImageSrc(), this.getMaskImageSrc());
                }
            }

            attachEnabledButtonListener() {
                if (!this.enabledCheckbox || this._boundElements.has(this.enabledCheckbox)) return;
                this._boundElements.add(this.enabledCheckbox);
                this.enabledCheckbox.addEventListener('change', () => {
                    this.updateActiveState();
                    this.updateActiveUnitCount();
                });
            }

            attachControlTypeRadioListener() {
                for (const radio of this.controlTypeRadios) {
                    if (this._boundElements.has(radio)) continue;
                    this._boundElements.add(radio);
                    radio.addEventListener('change', () => {
                        this.updateActiveControlType();
                    });
                }
            }

            attachImageUploadListener() {
                // Automatically check `enable` checkbox when image is uploaded.
                if (this.inputImage && !this._boundElements.has(this.inputImage)) {
                    this._boundElements.add(this.inputImage);
                    this.inputImage.addEventListener('change', (event) => {
                        if (!event.target.files) return;
                        if (this.enabledCheckbox && !this.enabledCheckbox.checked)
                            this.enabledCheckbox.click();
                    });
                }

                // Automatically check `enable` checkbox when JSON pose file is uploaded.
                const poseInput = this.tab.querySelector('.cnet-upload-pose input');
                if (poseInput && !this._boundElements.has(poseInput)) {
                    this._boundElements.add(poseInput);
                    poseInput.addEventListener('change', (event) => {
                        if (!event.target.files) return;
                        if (this.enabledCheckbox && !this.enabledCheckbox.checked)
                            this.enabledCheckbox.click();
                    });
                }
            }

            attachImageStateChangeObserver() {
                const image = this.inputImageContainer?.querySelector('img.forge-image');
                if (!image || !this.runPreprocessorButton || this._boundElements.has(image)) return;
                this._boundElements.add(image);
                let hadImage = false;
                new MutationObserver(() => {
                    const hasImage = !!canvasImageSrc(image);
                    if (hasImage === hadImage) return;
                    hadImage = hasImage;
                    if (hasImage) {
                        // enabling the run preprocessor button
                        this.runPreprocessorButton.removeAttribute("disabled");
                        this.runPreprocessorButton.title = 'Run preprocessor';
                    } else {
                        // disabling the run preprocessor button
                        this.runPreprocessorButton.setAttribute("disabled", true);
                        this.runPreprocessorButton.title = "No ControlNet input image available";
                    }
                }).observe(image, {
                    attributes: true,
                    attributeFilter: ['src'],
                });
            }

            /**
             * Observe send PNG info buttons in A1111, as they can also directly
             * set states of ControlNetUnit.
             */
            attachA1111SendInfoObserver() {
                const pasteButtons = gradioApp().querySelectorAll('#paste');
                const pngButtons = gradioApp().querySelectorAll(
                    this.isImg2Img ?
                        '#img2img_tab, #inpaint_tab' :
                        '#txt2img_tab'
                );

                for (const button of [...pasteButtons, ...pngButtons]) {
                    button.addEventListener('click', () => {
                        // The paste/send img generation info feature goes
                        // though gradio, which is pretty slow. Ideally we should
                        // observe the event when gradio has done the job, but
                        // that is not an easy task.
                        // Here we just do a 2 second delay until the refresh.
                        setTimeout(() => {
                            this.updateActiveState();
                            this.updateActiveUnitCount();
                        }, 2000);
                    });
                }
            }

            attachPresetDropdownObserver() {
                const presetDropDown = this.tab.querySelector('.cnet-preset-dropdown');
                if (!presetDropDown || this._boundElements.has(presetDropDown)) return;
                this._boundElements.add(presetDropDown);

                new MutationObserver((mutationsList) => {
                    for (const mutation of mutationsList) {
                        if (mutation.removedNodes.length > 0) {
                            setTimeout(() => {
                                this.updateActiveState();
                                this.updateActiveUnitCount();
                                this.updateActiveControlType();
                            }, 1000);
                            return;
                        }
                    }
                }).observe(presetDropDown, {
                    childList: true,
                    subtree: true,
                });
            }
            /**
             * Observer that triggers when the ControlNetUnit's accordion(tab) closes.
             */
            attachAccordionStateObserver() {
                const unitLabelWrap = this.tab.querySelector(':scope > .label-wrap') || this.tab.querySelector('.label-wrap');
                if (!unitLabelWrap) return;
                new MutationObserver((mutationsList) => {
                    for(const mutation of mutationsList) {
                        if (mutation.type === 'attributes' && mutation.attributeName === 'class') {
                            const newState = mutation.target.classList.contains('open');
                            if (this.tabOpen != newState) {
                                this.tabOpen = newState;
                                if (newState) {
                                    this.onAccordionOpen();
                                } else {
                                    this.onAccordionClose();
                                }
                            }
                        }
                    }
                }).observe(unitLabelWrap, { attributes: true, attributeFilter: ['class'] });
            }

            onAccordionOpen() {
                this.bindInnerControls();
                this.updateInputImageThumbnail();
            }

            onAccordionClose() {
                this.updateInputImageThumbnail();
            }
        }

        gradioApp().querySelectorAll('#controlnet').forEach(accordion => {
            for (const tab of accordion.querySelectorAll('.input-accordion')) {
                if (!tab.querySelector('.input-accordion-checkbox')) continue;
                let unitTab = cnetInitializedTabs.get(tab);
                if (!unitTab) {
                    unitTab = new ControlNetUnitTab(tab, accordion);
                    cnetInitializedTabs.set(tab, unitTab);
                } else {
                    unitTab.bindInnerControls();
                }
            }

            const labelWrap = accordion.querySelector(':scope > .label-wrap');
            if (!labelWrap) return;

            if (cnetAllAccordions.has(accordion)) return;
            cnetAllAccordions.add(accordion);

            const autoOpenUnit0 = () => {
                if (!labelWrap.classList.contains('open')) return;
                const unitNodes = [...accordion.querySelectorAll('.input-accordion')];
                if (!unitNodes.length) {
                    setTimeout(autoOpenUnit0, 30);
                    return;
                }
                if (unitNodes.every(tab => !tab.querySelector('.input-accordion-checkbox')?.checked && !tab.querySelector('.cnet-unit-enabled input')?.checked && !tab.querySelector('.label-wrap')?.classList.contains('open'))) {
                    unitNodes[0].querySelector('.label-wrap')?.click();
                }
            };

            // On open of main extension accordion, wait for Svelte accordion content mount then open unit 0 if idle.
            const observerAccordionOpen = new MutationObserver(function (mutations) {
                for (const mutation of mutations) {
                    if (mutation.target.classList.contains('open')) {
                        setTimeout(autoOpenUnit0, 0);
                    }
                }
            });
            observerAccordionOpen.observe(labelWrap, { attributes: true, attributeFilter: ['class'] });
            if (labelWrap.classList.contains('open')) {
                setTimeout(autoOpenUnit0, 0);
            }
        });
    }

    if (typeof onUiLoaded === 'function') {
        onUiLoaded(updateControlNetActiveUnits);
    }
    onUiUpdate(updateControlNetActiveUnits);
})();