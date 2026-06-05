// serve.mjs -- zero-dependency static dev server rooted at the project directory.
//
// Sets the two headers that make SharedArrayBuffer (and thus the threaded WASM build)
// usable, plus correct MIME types for .wasm / ES modules. Run from the repo root:
//   node web/serve.mjs        then open http://localhost:8080/web/
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const PORT = process.env.PORT || 8080;

const MIME = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm", ".css": "text/css",
  ".txt": "text/plain", ".bin": "application/octet-stream", ".map": "application/json",
};

http.createServer((req, res) => {
  // COOP/COEP: required for SharedArrayBuffer / cross-origin isolation.
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");

  let urlPath = decodeURIComponent(req.url.split("?")[0]);
  if (urlPath === "/") urlPath = "/web/index.html";
  let fsPath = path.join(ROOT, urlPath);
  if (!fsPath.startsWith(ROOT)) { res.writeHead(403); res.end("forbidden"); return; }
  // Directory request -> serve its index.html.
  try { if (fs.statSync(fsPath).isDirectory()) fsPath = path.join(fsPath, "index.html"); }
  catch { /* fall through to 404 below */ }

  fs.stat(fsPath, (err, st) => {
    if (err || !st.isFile()) { res.writeHead(404); res.end("not found: " + urlPath); return; }
    res.setHeader("Content-Type", MIME[path.extname(fsPath)] || "application/octet-stream");
    res.setHeader("Content-Length", st.size);
    res.setHeader("Cache-Control", "no-cache");
    fs.createReadStream(fsPath).pipe(res);
  });
}).listen(PORT, () => {
  console.log(`NoCloud dev server -> http://localhost:${PORT}/web/  (COOP/COEP enabled)`);
});
