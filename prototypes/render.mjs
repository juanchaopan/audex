import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = path.resolve(import.meta.dirname);
const outDir = path.join(root, "out");
fs.mkdirSync(outDir, { recursive: true });

const browserCandidates = [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
];

const browser = browserCandidates.find((p) => fs.existsSync(p));
if (!browser) {
  throw new Error("Neither Chrome nor Edge was found to render prototype PNGs.");
}

const targets = [
  { file: "tray-menu-states.html", width: 760, height: 480 },
  { file: "settings-general.html", width: 760, height: 730 },
  { file: "settings-general-error.html", width: 760, height: 740 },
  { file: "settings-models.html", width: 760, height: 1710 },
  { file: "settings-models-cuda-not-installed.html", width: 760, height: 1080 },
  { file: "settings-models-cuda-installing.html", width: 760, height: 1010 },
  { file: "settings-models-non-nvidia.html", width: 760, height: 840 },
  { file: "settings-audio-subtitles.html", width: 760, height: 710 },
  { file: "subtitle-overlay-active.html", width: 680, height: 320 },
  { file: "subtitle-overlay-idle.html", width: 680, height: 320 },
  { file: "app-icon-sizes.html", width: 720, height: 420 },
  { file: "installer-wizard-welcome.html", width: 620, height: 460 },
  { file: "installer-wizard-folder.html", width: 620, height: 460 },
  { file: "installer-wizard-progress.html", width: 620, height: 460 },
  { file: "installer-wizard-complete.html", width: 620, height: 460 },
];

const filter = process.argv.slice(2);
for (const t of targets) {
  if (filter.length > 0 && !filter.includes(t.file)) continue;
  const srcUrl = pathToFileURL(path.join(root, t.file)).href;
  const outPng = path.join(outDir, t.file.replace(/\.html$/, ".png"));
  execFileSync(
    browser,
    [
      "--headless=new",
      "--disable-gpu",
      "--hide-scrollbars",
      "--force-device-scale-factor=1",
      `--window-size=${t.width},${t.height}`,
      `--screenshot=${outPng}`,
      srcUrl,
    ],
    { stdio: "inherit" }
  );
  console.log(`Rendered ${path.basename(outPng)} (${t.width}x${t.height})`);
}
