// Monitors each generation tab's gallery and plays a notification sound / sends a browser notification when the leading item is new.

(function() {
    const lastHeadByTab = Object.create(null);

    let notificationButton = null;

    function getNotificationMediaSrc(el) {
        if (!el) return null;
        return el.currentSrc || el.src || (typeof el.getAttribute === "function" ? el.getAttribute("src") : null) || null;
    }

    function playNotificationAudio(app) {
        if (typeof opts !== "undefined" && opts.notification_audio === false) {
            return;
        }

        const notificationAudio = app.querySelector('#audio_notification audio');
        if (!notificationAudio) {
            return;
        }

        const rawVol = typeof opts !== "undefined" && opts.notification_volume !== undefined && opts.notification_volume !== null && opts.notification_volume !== ""
            ? Number(opts.notification_volume)
            : 100;
        const volume = Number.isFinite(rawVol) ? Math.max(0, Math.min(1, rawVol / 100.0)) : 1.0;

        notificationAudio.volume = volume;
        if (volume <= 0) {
            return;
        }

        try {
            notificationAudio.currentTime = 0;
        } catch (_) {
            // Ignore if media is not yet seekable.
        }

        const playPromise = notificationAudio.play();
        if (playPromise && typeof playPromise.catch === "function") {
            playPromise.catch(() => {});
        }
    }

    function sendBrowserNotification(headImg, galleryPreviews) {
        if (typeof document !== "undefined" && typeof document.hasFocus === "function" && document.hasFocus()) {
            return;
        }
        if (typeof Notification === "undefined" || Notification.permission !== "granted") {
            return;
        }

        // Multiple copies of the images are in the DOM when one is selected. Dedup with a Set to get the real number generated.
        const imgs = new Set(Array.from(galleryPreviews).map(getNotificationMediaSrc).filter(Boolean));
        const returnGrid = typeof opts !== "undefined" && opts.return_grid ? 1 : 0;
        const count = imgs.size > 1 ? Math.max(1, imgs.size - returnGrid) : 1;

        const notification = new Notification(
            'Stable Diffusion',
            {
                body: `Generated ${count} image${count > 1 ? 's' : ''}`,
                icon: headImg,
                image: headImg,
            }
        );

        notification.onclick = function(_) {
            if (typeof parent !== "undefined" && typeof parent.focus === "function") {
                parent.focus();
            }
            this.close();
        };
    }

    onAfterUiUpdate(function() {
        const app = gradioApp();
        if (!app) return;

        if (notificationButton == null || notificationButton.isConnected === false) {
            notificationButton = app.getElementById('request_notifications');

            if (notificationButton != null) {
                notificationButton.addEventListener('click', () => {
                    if (typeof Notification !== "undefined") {
                        void Notification.requestPermission();
                    }
                }, true);
            }
        }

        const tabs = typeof generationTabs !== "undefined" ? generationTabs : ["txt2img", "img2img", "video", "audio"];
        const newlyGenerated = [];

        for (const tab of tabs) {
            const resultsEl = app.getElementById(tab + "_results");
            if (!resultsEl) continue;

            const galleryPreviews = resultsEl.querySelectorAll('.thumbnail-item > img, .thumbnail-item > video');
            if (!galleryPreviews || galleryPreviews.length === 0) continue;

            const headImg = getNotificationMediaSrc(galleryPreviews[0]);
            if (!headImg || headImg === lastHeadByTab[tab]) continue;

            lastHeadByTab[tab] = headImg;
            newlyGenerated.push({ headImg, galleryPreviews });
        }

        if (newlyGenerated.length === 0) return;

        playNotificationAudio(app);

        for (const item of newlyGenerated) {
            sendBrowserNotification(item.headImg, item.galleryPreviews);
        }
    });
})();
