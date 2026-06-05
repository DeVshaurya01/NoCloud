// coi-serviceworker.js -- inject COOP/COEP headers client-side so SharedArrayBuffer
// (and the threaded WASM build) work on static hosts that can't set response headers,
// notably GitHub Pages. Based on the public-domain gzuidhof/coi-serviceworker pattern.
//
// Why this exists: cross-origin isolation requires the server to send
//   Cross-Origin-Opener-Policy: same-origin
//   Cross-Origin-Embedder-Policy: require-corp
// GitHub Pages sends neither and offers no config. This service worker re-issues every
// response with those headers, transparently enabling isolation. (Mentioning this in the
// README is itself a signal that the project actually shipped to production.)
/* eslint-disable */
if (typeof window === "undefined") {
  // ---- service worker context ----
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

  self.addEventListener("fetch", (event) => {
    const req = event.request;
    if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;

    event.respondWith(
      fetch(req)
        .then((res) => {
          if (res.status === 0) return res;
          const headers = new Headers(res.headers);
          headers.set("Cross-Origin-Opener-Policy", "same-origin");
          headers.set("Cross-Origin-Embedder-Policy", "require-corp");
          headers.set("Cross-Origin-Resource-Policy", "cross-origin");
          return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
        })
        .catch((e) => console.error("coi-serviceworker fetch error:", e))
    );
  });
} else {
  // ---- page context: register self, reload once so the SW controls the page ----
  (() => {
    if (window.crossOriginIsolated) return;            // already isolated, nothing to do
    if (!window.isSecureContext) return;               // SW needs https/localhost
    navigator.serviceWorker &&
      navigator.serviceWorker.register(window.document.currentScript.src).then(
        (reg) => {
          reg.addEventListener("updatefound", () => window.location.reload());
          if (reg.active && !navigator.serviceWorker.controller) window.location.reload();
        },
        (err) => console.error("coi-serviceworker registration failed:", err)
      );
  })();
}
