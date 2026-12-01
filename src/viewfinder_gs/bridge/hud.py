"""Self-contained HTML page served at ``/`` by the Viewfinder bridge server.

No external scripts, fonts or stylesheets. The page talks only to the local
JSON/PNG endpoints exposed by :mod:`viewfinder_gs.bridge.server`.
"""

from __future__ import annotations

HUD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Viewfinder</title>
<style>
  :root {
    --bg: #fafaf9;
    --sunken: #f1f1ef;
    --line: #e3e3df;
    --line-strong: #c9c9c4;
    --ink: #1c1c1a;
    --ink-2: #5f5f5a;
    --ink-3: #a2a29c;
    --accent: #d9502a;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color-scheme: light dark;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #151514;
      --sunken: #1c1c1b;
      --line: #2b2b29;
      --line-strong: #3d3d3a;
      --ink: #ebebe8;
      --ink-2: #a5a5a0;
      --ink-3: #6a6a65;
      --accent: #f2683d;
    }
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    background: var(--bg);
    color: var(--ink);
    font: 14px/1.45 var(--sans);
    -webkit-font-smoothing: antialiased;
  }

  .bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px 24px;
    padding: 12px 24px;
    border-bottom: 1px solid var(--line);
  }
  .brand { display: flex; align-items: baseline; gap: 12px; min-width: 0; }
  .brand h1 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }
  .meta { color: var(--ink-3); font-size: 13px; white-space: nowrap; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .counter {
    font-family: var(--mono);
    font-size: 13px;
    color: var(--ink-2);
    padding: 0 8px;
    min-width: 64px;
    text-align: center;
    font-variant-numeric: tabular-nums;
  }

  button, select {
    font: inherit;
    font-size: 13px;
    height: 32px;
    padding: 0 12px;
    color: var(--ink);
    background: transparent;
    border: 1px solid var(--line-strong);
    border-radius: 6px;
  }
  select { padding-right: 8px; max-width: 260px; }
  button { cursor: pointer; }
  button:hover:not(:disabled), select:hover:not(:disabled) { border-color: var(--ink-2); }
  button:focus-visible, select:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  button:disabled, select:disabled { opacity: 0.4; cursor: default; }
  button.primary { background: var(--ink); border-color: var(--ink); color: var(--bg); min-width: 92px; }
  button.primary:hover:not(:disabled) { border-color: var(--ink); opacity: 0.88; }
  button.quiet { border-color: transparent; color: var(--ink-2); }
  button[aria-pressed="true"] { border-color: var(--ink); color: var(--ink); }

  main {
    max-width: 1320px;
    margin: 0 auto;
    padding: 24px;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 360px;
    gap: 24px;
    align-items: start;
  }

  .stage { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
  .viewport { position: relative; background: var(--sunken); }
  #orbitCanvas {
    display: block;
    width: 100%;
    height: min(64vh, 600px);
    min-height: 300px;
    cursor: grab;
    touch-action: none;
  }
  #cameraVideo {
    display: none;
    width: 100%;
    height: min(64vh, 600px);
    min-height: 300px;
    object-fit: cover;
    background: #000;
  }
  .stage.camera-on #orbitCanvas, .stage.camera-on .legend { display: none; }
  .stage.camera-on #cameraVideo { display: block; }

  .legend {
    position: absolute;
    top: 12px;
    left: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    color: var(--ink-2);
    pointer-events: none;
  }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .sw { width: 8px; height: 8px; border-radius: 1px; }
  .sw.cap { border: 1px solid var(--ink-2); }
  .sw.cur { background: var(--ink); }
  .sw.next { background: var(--accent); }
  .sw.held { border: 1px dashed var(--ink-2); }

  .metrics {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px 32px;
    padding: 12px 16px;
    border-top: 1px solid var(--line);
  }
  .metric { display: flex; align-items: baseline; gap: 8px; }
  .metric .k { font-size: 12px; color: var(--ink-3); }
  .metric .v { font-family: var(--mono); font-size: 14px; font-variant-numeric: tabular-nums; }
  .metric .u, .metric .d { font-family: var(--mono); font-size: 12px; color: var(--ink-2); }
  #sparkCanvas { display: block; width: 140px; height: 28px; margin-left: auto; }

  .side { display: flex; flex-direction: column; gap: 24px; }
  .prompt .label { font-size: 12px; color: var(--ink-3); margin-bottom: 6px; }
  .prompt p { margin: 0; }
  #promptText { font-size: 20px; line-height: 1.35; font-weight: 500; letter-spacing: -0.01em; }
  .note { margin-top: 8px !important; font-size: 13px; color: var(--ink-2); }

  .previews { display: grid; gap: 16px; }
  figure { margin: 0; }
  .frame {
    aspect-ratio: 16 / 9;
    background: var(--sunken);
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow: hidden;
  }
  .frame img { display: block; width: 100%; height: 100%; object-fit: contain; }
  .frame img:not([src]) { visibility: hidden; }
  figcaption { margin-top: 6px; font-size: 12px; color: var(--ink-2); }

  /* ---------------- game mode */
  body:not(.play) .game-only { display: none !important; }
  body.play .coach-only { display: none !important; }
  [hidden] { display: none !important; }
  .chip-btn { display: inline-flex; align-items: center; gap: 6px; }
  .chip-btn .lvl { font-size: 11px; color: var(--ink-3); }
  .lvl-dots { letter-spacing: 1px; color: var(--accent); font-size: 10px; }

  .toast {
    position: absolute;
    top: 40px;
    left: 50%;
    transform: translateX(-50%);
    padding: 6px 14px;
    border-radius: 999px;
    background: var(--ink);
    color: var(--bg);
    font: 600 18px/1.2 var(--mono);
    opacity: 0;
    pointer-events: none;
    white-space: nowrap;
  }
  .toast.neg { background: var(--line-strong); color: var(--ink); }
  .toast.show { animation: pop 1.8s ease-out forwards; }
  @keyframes pop {
    0% { opacity: 0; transform: translate(-50%, 8px) scale(0.9); }
    12% { opacity: 1; transform: translate(-50%, 0) scale(1.06); }
    75% { opacity: 1; transform: translate(-50%, 0) scale(1); }
    100% { opacity: 0; transform: translate(-50%, -8px); }
  }
  @media (prefers-reduced-motion: reduce) {
    .toast.show { animation: fade 1.8s linear forwards; }
    @keyframes fade { 0%, 75% { opacity: 1; } 100% { opacity: 0; } }
  }

  .busy {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    background: color-mix(in srgb, var(--sunken) 70%, transparent);
    font-size: 15px;
    font-weight: 500;
    color: var(--ink);
    pointer-events: none;
  }
  .busy small { font-size: 12px; font-weight: 400; color: var(--ink-2); }
  .spinner {
    width: 22px; height: 22px; border-radius: 50%;
    border: 2px solid var(--line-strong); border-top-color: var(--accent);
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .canvas-tip {
    position: absolute;
    left: 50%;
    bottom: 12px;
    transform: translateX(-50%);
    padding: 5px 12px;
    border-radius: 999px;
    background: var(--bg);
    border: 1px solid var(--line);
    font-size: 12px;
    color: var(--ink-2);
    white-space: nowrap;
    pointer-events: none;
    transition: border-color 0.2s, color 0.2s;
  }
  .canvas-tip.nudge { border-color: var(--accent); color: var(--ink); }
  .sw.ring { border: 1.5px solid var(--accent); border-radius: 50%; }
  .sw.mine { background: var(--ink); }
  .sw.aipath { border-top: 2px dashed var(--accent); height: 0; width: 14px; border-radius: 0; }

  body.play #orbitCanvas { height: min(50vh, 480px); }
  body.play #promptText { font-size: 18px; }
  .game-shots { border-top: 1px solid var(--line); padding: 14px 16px 16px; }
  .game-shots .previews { grid-template-columns: 1fr 1fr; gap: 14px; }
  .game-shots figcaption { font-weight: 500; color: var(--ink); }
  .race { display: grid; gap: 8px; padding: 14px; border: 1px solid var(--line); border-radius: 8px; }
  .race-row { display: grid; grid-template-columns: 88px 1fr 52px; align-items: center; gap: 10px; }
  .race-row .who { font-size: 13px; font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .race-row.ai .who { color: var(--ink-2); font-weight: 400; }
  .track { height: 10px; border-radius: 5px; background: var(--sunken); overflow: hidden; }
  .track i { display: block; height: 100%; width: 0; border-radius: 5px; transition: width 0.5s ease-out; }
  .race-row.you .track i { background: var(--ink); }
  .race-row.ai .track i { background: var(--line-strong); }
  .race-row .pts { font: 600 16px/1 var(--mono); text-align: right; font-variant-numeric: tabular-nums; }
  .race-row.ai .pts { color: var(--ink-2); font-weight: 400; }
  .race-note { margin: 2px 0 0; font-size: 12px; color: var(--ink-3); }
  .race-note b { color: var(--ink); font-weight: 600; }

  .pips { display: flex; gap: 4px; margin-top: 12px; flex-wrap: wrap; }
  .pips i { width: 16px; height: 6px; border-radius: 2px; background: var(--line); }
  .pips i.on { background: var(--ink); }
  .pips i.hinted { background: var(--accent); }
  .shot-line { margin-top: 10px !important; font-size: 13px; color: var(--ink-2); font-family: var(--mono); }
  .shot-line b { color: var(--ink); }
  .shot-why { margin-top: 4px !important; font-size: 12px; color: var(--ink-3); }

  dialog.sheet {
    width: min(880px, calc(100vw - 32px));
    max-height: calc(100vh - 32px);
    padding: 0;
    border: 1px solid var(--line-strong);
    border-radius: 12px;
    background: var(--bg);
    color: var(--ink);
  }
  dialog.sheet::backdrop { background: rgba(0, 0, 0, 0.5); }
  dialog#intro { width: min(640px, calc(100vw - 32px)); }
  .sheet-head { padding: 22px 24px 6px; }
  .sheet-head .label { font-size: 12px; color: var(--ink-3); }
  .sheet-head h2 { margin: 4px 0 0; font-size: 26px; letter-spacing: -0.02em; line-height: 1.2; }
  .how { margin: 10px 0 4px; padding: 0 24px; list-style: none; display: grid; gap: 10px; counter-reset: how; }
  .how li { display: grid; grid-template-columns: 26px 1fr; gap: 10px; align-items: start; font-size: 14px; color: var(--ink-2); }
  .how li::before {
    counter-increment: how; content: counter(how);
    width: 22px; height: 22px; border-radius: 50%; background: var(--ink); color: var(--bg);
    display: grid; place-items: center; font: 600 12px/1 var(--sans);
  }
  .how b { color: var(--ink); font-weight: 600; }
  .sec-label { padding: 14px 24px 6px; font-size: 12px; color: var(--ink-3); }
  .budget-pick { display: flex; align-items: center; gap: 8px; padding: 0 24px; flex-wrap: wrap; }
  .budget-pick button { min-width: 64px; }
  .budget-pick .hint { font-size: 12px; color: var(--ink-3); }
  .opps { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 8px; padding: 0 24px; }
  .opp {
    height: auto; text-align: left; padding: 10px 12px; display: grid; gap: 2px;
    border-radius: 8px; background: transparent;
  }
  .opp[aria-checked="true"] { border-color: var(--accent); box-shadow: inset 0 0 0 1px var(--accent); }
  .opp .n { font-weight: 600; font-size: 14px; display: flex; justify-content: space-between; gap: 8px; }
  .opp .b { font-size: 12px; color: var(--ink-2); line-height: 1.35; }
  .opp .t { font-size: 11px; color: var(--ink-3); }
  .sheet-actions { display: flex; gap: 8px; justify-content: flex-end; align-items: center; padding: 18px 24px 22px; flex-wrap: wrap; }
  .sheet-actions .spacer { flex: 1; }
  .sheet-actions .quiet-link { font-size: 12px; color: var(--ink-3); }
  button.big { height: 40px; padding: 0 18px; font-size: 14px; font-weight: 600; }

  dialog#splat3d { width: min(1240px, calc(100vw - 32px)); }
  .splat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; padding: 10px 24px 6px; }
  .splat-frame { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--sunken); }
  .splat-frame canvas { display: block; width: 100%; height: min(56vh, 520px); cursor: grab; touch-action: none; }
  .splat-grid figcaption { font-weight: 500; color: var(--ink); }
  .res-head h2.win { color: var(--accent); }
  .versus { display: flex; align-items: baseline; gap: 14px; padding: 6px 24px 0; font-family: var(--mono); flex-wrap: wrap; }
  .versus .s { font-size: 30px; font-weight: 600; font-variant-numeric: tabular-nums; }
  .versus .w { font: 13px var(--sans); color: var(--ink-2); }
  .versus .dash { color: var(--ink-3); }
  .res-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; padding: 14px 24px 6px; }
  .res-grid figcaption { font-size: 12px; }
  .ready-row { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; margin-top: 10px; }
  .ready-note { margin: 0; font-size: 12px; color: var(--ink-2); flex: 1 1 220px; }
  .ready-note.ok { color: var(--accent); font-weight: 600; }
  .hd-box { margin: 4px 24px 0; display: grid; gap: 6px; font-size: 13px; }
  .hd-box:empty { display: none; }
  .hd-row { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; padding: 8px 10px; border: 1px solid var(--line); border-radius: 8px; }
  .hd-row b { min-width: 72px; }
  .hd-badge { font-weight: 600; }
  .hd-badge.ok { color: var(--accent); }
  .hd-row small { color: var(--ink-3); flex-basis: 100%; }
  .res-table { width: calc(100% - 48px); margin: 6px 24px 8px; border-collapse: collapse; font-size: 13px; }
  .res-table th, .res-table td { padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; }
  .res-table th:first-child { text-align: left; color: var(--ink-2); font-weight: 400; }
  .res-table th small { display: block; color: var(--ink-3); font-size: 11px; }
  .res-table thead th { color: var(--ink-3); font-size: 12px; }
  .res-table td { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .res-table tr.total td, .res-table tr.total th { font-size: 15px; font-weight: 600; color: var(--ink); border-bottom: 0; }
  .res-table td .win { margin-left: 6px; font-family: var(--sans); font-size: 11px; color: var(--accent); }
  .res-note { padding: 0 24px; margin: 4px 0; font-size: 12px; color: var(--ink-3); }

  @media (max-width: 900px) {
    .bar { padding: 12px 16px; }
    main { grid-template-columns: 1fr; padding: 16px; gap: 16px; }
    .side { order: -1; gap: 16px; }
    .previews { grid-template-columns: 1fr 1fr; gap: 12px; }
    #orbitCanvas, #cameraVideo { height: 70vw; max-height: 480px; min-height: 260px; }
  }
  @media (max-width: 520px) {
    .controls { width: 100%; gap: 6px; }
    .controls select { flex: 1 1 100%; max-width: none; }
    .controls button { padding: 0 10px; }
    button.primary { min-width: 0; }
    .counter { margin-right: auto; padding: 0; min-width: 0; text-align: left; }
    #promptText { font-size: 18px; }
    .res-grid { grid-template-columns: 1fr 1fr; }
    .res-grid figure:first-child { grid-column: 1 / -1; }
    .race-row { grid-template-columns: 72px 1fr 48px; }
    body.play #orbitCanvas { height: 68vw; min-height: 240px; }
    body.play #promptText { font-size: 16px; }
    .game-shots { padding: 10px; }
    .game-shots .previews { gap: 10px; }
    .canvas-tip { font-size: 11px; max-width: calc(100% - 24px); overflow: hidden; text-overflow: ellipsis; }
    .sheet-head h2 { font-size: 21px; }
    .splat-grid { grid-template-columns: 1fr; padding: 8px 16px; }
    .splat-frame canvas { height: 56vw; }
    .metrics { gap: 8px 20px; }
  }
</style>
</head>
<body>
<header class="bar">
  <div class="brand">
    <h1>Viewfinder</h1>
    <span class="meta" id="sceneMeta"></span>
  </div>
  <div class="controls coach-only">
    <select id="sceneSelect" aria-label="Scene" hidden></select>
    <select id="policySelect" aria-label="Policy"></select>
    <span class="counter" id="counter" title="Shots captured">&ndash; / &ndash;</span>
    <button id="captureBtn" class="primary" type="button">Capture</button>
    <button id="autoBtn" type="button" aria-pressed="false">Auto</button>
    <button id="resetBtn" type="button">Reset</button>
    <button id="cameraBtn" class="quiet" type="button" aria-pressed="false">Camera</button>
    <button id="playBtn" type="button">Play the game</button>
  </div>
  <div class="controls game-only">
    <button id="oppBtn" class="chip-btn" type="button" title="Change opponent">vs <b id="oppName">AI</b> <span class="lvl-dots" id="oppDots"></span></button>
    <button id="hintBtn" type="button" title="Show where your opponent took this photo. Costs points.">Peek at AI &minus;30</button>
    <button id="resultsBtn" type="button" hidden>Results</button>
    <button id="splatBtn" type="button" hidden>3D models</button>
    <button id="newBtn" type="button">New round</button>
    <button id="researchBtn" class="quiet" type="button">Research view</button>
  </div>
</header>

<main>
  <section class="stage" id="stage">
    <div class="viewport">
      <canvas id="orbitCanvas" aria-label="Scene and camera positions. Drag to rotate, scroll to zoom."></canvas>
      <video id="cameraVideo" autoplay playsinline muted></video>
      <div class="toast" id="toast" aria-hidden="true"></div>
      <div class="legend coach-only" aria-hidden="true">
        <span><i class="sw cap"></i>Captured</span>
        <span><i class="sw cur"></i>Current</span>
        <span><i class="sw next"></i>Next</span>
        <span><i class="sw held"></i>Held-out</span>
      </div>
      <div class="legend game-only" aria-hidden="true">
        <span><i class="sw ring"></i>Photo spot</span>
        <span><i class="sw mine"></i>Your photos</span>
        <span><i class="sw held"></i>Goal camera</span>
        <span id="legendAi" hidden><i class="sw aipath"></i><span id="legendAiName">AI&rsquo;s path</span></span>
        <span id="legendHint" hidden><i class="sw next"></i>AI&rsquo;s pick</span>
      </div>
      <div class="canvas-tip game-only" id="canvasTip">Click an orange ring to take a photo &middot; drag to look around</div>
      <div class="busy" id="busyOverlay" hidden><div class="spinner"></div><span id="busyText">Developing photo&hellip;</span><small id="busySub">Updating your 3D model</small></div>
    </div>
    <div class="game-shots game-only" id="gameShots"></div>
    <div class="metrics coach-only">
      <div class="metric"><span class="k">PSNR</span><span class="v" id="mPsnr">&ndash;</span><span class="u">dB</span><span class="d" id="mDelta"></span></div>
      <div class="metric"><span class="k">SSIM</span><span class="v" id="mSsim">&ndash;</span></div>
      <div class="metric"><span class="k">Travel</span><span class="v" id="mTravel">&ndash;</span><span class="u">m</span></div>
      <canvas id="sparkCanvas" aria-label="PSNR per shot"></canvas>
    </div>
  </section>

  <aside class="side">
    <div class="race game-only" aria-live="polite">
      <div class="race-row you"><span class="who">You</span><div class="track"><i id="youBar"></i></div><span class="pts" id="youPts">0</span></div>
      <div class="race-row ai"><span class="who" id="aiWho">AI</span><div class="track"><i id="aiBar"></i></div><span class="pts" id="aiPts">0</span></div>
      <p class="race-note" id="raceNote">Points after the same number of photos.</p>
    </div>
    <div class="prompt" aria-live="polite">
      <div class="label" id="promptLabel">Next</div>
      <p id="promptText">Loading&hellip;</p>
      <p class="note" id="note" hidden></p>
      <p class="shot-line game-only" id="shotLine" hidden></p>
      <p class="shot-why game-only" id="shotWhy" hidden></p>
      <div class="pips game-only" id="pips" aria-hidden="true"></div>
      <div class="ready-row">
        <button id="readyBtn" type="button" title="Rebuilds the model with a few of your photos left out and checks how well it predicts them">Can I stop now?</button>
        <p class="ready-note" id="readyNote" aria-live="polite" hidden></p>
      </div>
    </div>
    <div class="previews" id="previews">
      <figure class="game-only" id="truthFig">
        <div class="frame"><img id="truthImg" alt="The real photo your 3D model is trying to match"></div>
        <figcaption>Goal: the real photo</figcaption>
      </figure>
      <figure>
        <div class="frame"><img id="witnessImg" alt="Render of the 3D model from the goal camera"></div>
        <figcaption><span class="coach-only">Held-out view</span><span class="game-only">Your 3D model from the same spot</span></figcaption>
      </figure>
      <figure class="coach-only">
        <div class="frame"><img id="targetImg" alt="Render from the next suggested camera"></div>
        <figcaption>Next view</figcaption>
      </figure>
    </div>
  </aside>
</main>

<dialog id="intro" class="sheet" aria-labelledby="introTitle">
  <div class="sheet-head">
    <div class="label" id="introLabel">Photo duel</div>
    <h2 id="introTitle">Can you out-shoot the AI?</h2>
  </div>
  <ol class="how">
    <li><span>You get <b id="introBudget">10 photos</b> of a real scene. A 3D model is built from <b>only your photos</b>.</span></li>
    <li><span><b>Click an orange ring</b> to take a photo from that spot. Drag to look around, scroll to zoom.</span></li>
    <li><span><b>Score points</b> each time your 3D model gets closer to a hidden real photo (shown under the 3D view). Long walks between photos cost a few points.</span></li>
    <li><span>Your opponent already played this exact scene. <b>Beat its score</b> after the same number of photos.</span></li>
  </ol>
  <div id="sceneWrap" hidden>
    <div class="sec-label" id="sceneLabel">Scene</div>
    <div class="budget-pick" id="scenePick" role="group" aria-labelledby="sceneLabel"></div>
  </div>
  <div class="sec-label" id="budgetLabel">Number of photos</div>
  <div class="budget-pick" role="group" aria-labelledby="budgetLabel">
    <button type="button" data-budget="15" aria-pressed="false">15</button>
    <button type="button" data-budget="30" aria-pressed="false">30</button>
    <button type="button" data-budget="45" aria-pressed="false">45</button>
    <button type="button" data-budget="60" aria-pressed="false">60</button>
    <span class="hint">More photos build a sharper model. Rounds take longer. Outdoor objects need about 30 for a usable final splat, rooms 45–60.</span>
  </div>
  <div class="sec-label">Choose your opponent</div>
  <div class="opps" id="opps" role="radiogroup" aria-label="Opponent"></div>
  <div class="sheet-actions">
    <span class="quiet-link" id="introBest"></span>
    <span class="spacer"></span>
    <button id="introStart" class="primary big" type="button">Start round</button>
  </div>
</dialog>

<dialog id="results" class="sheet res-head-wrap" aria-labelledby="resTitle">
  <div class="sheet-head res-head">
    <div class="label" id="resLabel">Round over</div>
    <h2 id="resTitle"></h2>
  </div>
  <div class="versus" id="resVersus"></div>
  <div class="res-grid">
    <figure id="resTruthFig">
      <div class="frame"><img id="resTruth" alt="The real photo"></div>
      <figcaption>Real photo (the goal)</figcaption>
    </figure>
    <figure>
      <div class="frame"><img id="resPlayer" alt="Your 3D model from the goal camera"></div>
      <figcaption>Your 3D model</figcaption>
    </figure>
    <figure>
      <div class="frame"><img id="resOpponent" alt="The AI's 3D model from the goal camera"></div>
      <figcaption id="resOppCap">AI&rsquo;s 3D model</figcaption>
    </figure>
  </div>
  <table class="res-table">
    <thead><tr><th></th><th>You</th><th id="resOppHead">AI</th></tr></thead>
    <tbody id="resBody"></tbody>
  </table>
  <p class="res-note" id="resNote"></p>
  <p class="res-note" id="resSaved"></p>
  <div class="hd-box" id="resHd" aria-live="polite"></div>
  <div class="sheet-actions">
    <button id="resHdBtn" type="button" title="Run the full 3D reconstruction on each side's photos">Build final HD splats</button>
    <button id="res3d" type="button" hidden>Compare 3D models</button>
    <button id="resClose" type="button">Compare paths</button>
    <button id="resOpp" type="button">Change opponent</button>
    <button id="resSame" type="button">Rematch same scene</button>
    <button id="resNew" class="primary big" type="button">Next round</button>
  </div>
</dialog>

<dialog id="splat3d" class="sheet" aria-labelledby="splatTitle">
  <div class="sheet-head">
    <div class="label">3D comparison</div>
    <h2 id="splatTitle">Look around both 3D models</h2>
  </div>
  <p class="res-note">Drag either view to turn both together. Scroll to zoom. Double-click to reset.</p>
  <div class="splat-grid">
    <figure>
      <div class="splat-frame"><canvas id="splatYou" aria-label="Your 3D model. Drag to rotate, scroll to zoom."></canvas></div>
      <figcaption id="splatYouCap">Your 3D model</figcaption>
    </figure>
    <figure>
      <div class="splat-frame"><canvas id="splatAi" aria-label="The AI's 3D model. Drag to rotate, scroll to zoom."></canvas></div>
      <figcaption id="splatAiCap">AI&rsquo;s 3D model</figcaption>
    </figure>
  </div>
  <p class="res-note" id="splatMode" aria-live="polite"></p>
  <p class="res-note" id="splatNote"></p>
  <div class="sheet-actions">
    <button id="splatGoal" type="button" title="See exactly what the goal camera sees">View from goal camera</button>
    <button id="splatReset" type="button">Reset view</button>
    <button id="splatBack" class="primary big" type="button">Back to results</button>
  </div>
</dialog>

<script>
"use strict";

const $ = (id) => document.getElementById(id);
const el = {
  stage: $("stage"),
  meta: $("sceneMeta"),
  policy: $("policySelect"),
  scene: $("sceneSelect"),
  counter: $("counter"),
  capture: $("captureBtn"),
  auto: $("autoBtn"),
  reset: $("resetBtn"),
  camera: $("cameraBtn"),
  orbit: $("orbitCanvas"),
  video: $("cameraVideo"),
  spark: $("sparkCanvas"),
  promptLabel: $("promptLabel"),
  prompt: $("promptText"),
  note: $("note"),
  witness: $("witnessImg"),
  target: $("targetImg"),
  truth: $("truthImg"),
  truthFig: $("truthFig"),
  play: $("playBtn"),
  research: $("researchBtn"),
  opp: $("oppBtn"),
  oppName: $("oppName"),
  oppDots: $("oppDots"),
  hint: $("hintBtn"),
  newBtn: $("newBtn"),
  resultsBtn: $("resultsBtn"),
  splatBtn: $("splatBtn"),
  splat3d: $("splat3d"),
  youPts: $("youPts"),
  aiPts: $("aiPts"),
  youBar: $("youBar"),
  aiBar: $("aiBar"),
  aiWho: $("aiWho"),
  raceNote: $("raceNote"),
  shotLine: $("shotLine"),
  shotWhy: $("shotWhy"),
  pips: $("pips"),
  toast: $("toast"),
  tip: $("canvasTip"),
  busy: $("busyOverlay"),
  busyText: $("busyText"),
  busySub: $("busySub"),
  legendAi: $("legendAi"),
  legendAiName: $("legendAiName"),
  legendHint: $("legendHint"),
  intro: $("intro"),
  previews: $("previews"),
  gameShots: $("gameShots"),
  side: document.querySelector(".side"),
  introBudget: $("introBudget"),
  introBest: $("introBest"),
  introStart: $("introStart"),
  opps: $("opps"),
  results: $("results"),
  psnr: $("mPsnr"),
  delta: $("mDelta"),
  ssim: $("mSsim"),
  travel: $("mTravel"),
};

const HOME_VIEW = { yaw: 0.65, pitch: 0.42, dist: 2.85 };
const view = { ...HOME_VIEW };

let state = null;
let points = [];
let busy = false;
let autoOn = false;
let stream = null;
let orient = { alpha: 0, beta: 30, active: false };
let hits = [];
let shownVersion = -1;
let colors = readColors();

// Game mode
const GAME_VIEW = { yaw: 0.65, pitch: 0.55, dist: 2.3 };
let play = !/[?&]mode=research\b/.test(location.search);
let ghost = null;            // AI's pre-played round: {policy_spec, score_curve, captured_indices}
let hints = 0;
let hintedShots = new Set(); // captured_count values at which the player peeked
let gameBudget = 10;
let match = null;
let truthOk = true;
let chosenOpp = null;
let lastShot = null;
let pendingOpp = null;       // opponent currently playing its ghost round
let hoverIdx = -1;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function readColors() {
  const css = getComputedStyle(document.documentElement);
  const get = (name) => css.getPropertyValue(name).trim();
  return { ink: get("--ink"), ink2: get("--ink-2"), ink3: get("--ink-3"), accent: get("--accent"), bg: get("--bg") };
}

// ---------------------------------------------------------------- API

async function api(path, body) {
  const opts = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Request failed (" + res.status + ")");
  return data;
}

async function run(path, body) {
  if (busy) return false;
  setBusy(true);
  setNote("");
  try {
    state = await api(path, body);
    render();
    return true;
  } catch (err) {
    setNote(err.message);
    if (state) syncPolicies();
    return false;
  } finally {
    setBusy(false);
  }
}

function setNote(text) {
  el.note.textContent = text || "";
  el.note.hidden = !text;
}

function setBusy(on, text, sub) {
  busy = on;
  el.capture.textContent = on ? "Capturing\u2026" : "Capture";
  if (play && on && text) {
    el.busyText.textContent = text;
    el.busySub.textContent = sub || "";
    el.busy.hidden = false;
  } else if (!on) {
    el.busy.hidden = true;
  }
  updateControls();
}

function updateControls() {
  const done = !state || state.done;
  const locked = busy || autoOn;
  el.capture.disabled = locked || done;
  el.reset.disabled = locked;
  el.policy.disabled = locked;
  el.scene.disabled = locked;
  el.auto.disabled = !autoOn && (busy || done);
  el.play.disabled = locked;
  el.hint.disabled = busy || done || !ghost || !!match || hintShown();
  el.newBtn.disabled = busy;
  el.opp.disabled = busy;
}

// ---------------------------------------------------------------- actions

el.capture.addEventListener("click", () => {
  const payload = stream && orient.active ? devicePose() : { mode: "follow_coach" };
  run("/api/step", payload);
});

el.reset.addEventListener("click", () => run("/api/reset", { policy: el.policy.value }));

el.policy.addEventListener("change", () => run("/api/policy", { policy: el.policy.value, reset: true }));

// ---------------------------------------------------------------- scenes

const SCENE_LABELS = {
  truck: ["Truck", "outdoor object"],
  train: ["Train", "outdoor object"],
  playroom: ["Playroom", "indoor room"],
  drjohnson: ["Dr Johnson", "indoor room"],
};
function sceneLabel(key, long) {
  const l = SCENE_LABELS[key];
  if (!l) return key;
  return long ? l[0] + " \u00b7 " + l[1] : l[0];
}

// The goal photo depends on the scene, so its URL does too (otherwise the browser keeps the old one).
function truthUrl() {
  return "/api/render/truth.png?s=" + encodeURIComponent((state && (state.scene_key || state.scene_name)) || "");
}

async function loadPoints() {
  try { points = (await api("/api/pointcloud")).points || []; } catch (_) { points = []; }
}

function syncScenes() {
  const list = (state && state.scenes) || [];
  el.scene.hidden = list.length < 2;
  $("sceneWrap").hidden = list.length < 2;
  if (Array.from(el.scene.options).map((o) => o.value).join() !== list.join()) {
    el.scene.replaceChildren(...list.map((k) => {
      const o = document.createElement("option");
      o.value = k;
      o.textContent = sceneLabel(k, true);
      return o;
    }));
  }
  if (state && state.scene_key) el.scene.value = state.scene_key;
}

function renderScenePick() {
  const list = (state && state.scenes) || [];
  $("scenePick").replaceChildren(...list.map((k) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.scene = k;
    b.textContent = sceneLabel(k, false);
    b.title = sceneLabel(k, true);
    b.setAttribute("aria-pressed", String(state && k === state.scene_key));
    b.addEventListener("click", () => chooseScene(k));
    return b;
  }));
}

async function chooseScene(key) {
  if (busy || !state || key === state.scene_key) return;
  const pick = $("scenePick");
  const btns = pick.querySelectorAll("button");
  btns.forEach((b) => { b.disabled = true; });
  const target = pick.querySelector('[data-scene="' + key + '"]');
  if (target) target.textContent = "Loading\u2026";
  setBusy(true, "Loading " + sceneLabel(key, false) + "\u2026", "Preparing the photos and the 3D trainer");
  setNote("");
  try {
    state = await api("/api/scene", { scene: key, budget: play ? gameBudget : undefined });
    ghost = null;
    match = null;
    await loadPoints();
  } catch (err) {
    setNote(err.message);
  } finally {
    setBusy(false);
  }
  render();
  if (el.intro.open) {
    renderScenePick();
    const best = readBest();
    el.introBest.textContent = best === null ? "" : "Your best on this scene: " + best + " pts";
  }
}

el.scene.addEventListener("change", () => chooseScene(el.scene.value));

// ---------------------------------------------------------------- game mode

const LEVELS = ["", "Easy", "Medium", "Hard", "Expert"];
const OPPONENTS = [
  { test: (s) => s === "random", name: "Rookie", level: 1, blurb: "Takes photos from random spots." },
  { test: (s) => s === "farthest", name: "Wanderer", level: 2, blurb: "Always heads to the spot farthest from its other photos." },
  { test: (s) => s === "coverage", name: "Surveyor", level: 3, blurb: "Spreads its photos evenly around the scene." },
  { test: (s) => s === "fps", name: "Planner", level: 4, blurb: "Plans photos so no angle is left far from a shot: the fastest route to a usable final splat." },
  { test: (s) => s === "uncertainty", name: "Inspector", level: 4, blurb: "Studies its own 3D model and shoots where it looks blurriest." },
  { test: (s) => /travel/i.test(s), name: "Hiker", level: 2, blurb: "Neural network trained by trial and error to score well while walking less." },
  { test: (s) => /quality/i.test(s), name: "Prodigy", level: 4, blurb: "Neural network trained by trial and error to make the sharpest model." },
  { test: (s) => /attention|visual|ppo|\\.pt$|\\.npz$/i.test(s), name: "Neural", level: 4, blurb: "Neural network trained by trial and error on many practice rounds." },
];

function opponentProfiles() {
  const specs = (state && state.available_policies) || [];
  const labels = (state && state.policy_labels) || {};
  const out = specs.map((spec) => {
    const p = OPPONENTS.find((o) => o.test(spec)) || { name: labels[spec] || spec, level: 2, blurb: "" };
    return { spec, name: p.name, level: p.level, blurb: p.blurb, tech: labels[spec] || spec };
  });
  const counts = {};
  out.forEach((p) => { counts[p.name] = (counts[p.name] || 0) + 1; });
  const seen = {};
  out.forEach((p) => {
    if (counts[p.name] > 1) { seen[p.name] = (seen[p.name] || 0) + 1; p.name += " " + seen[p.name]; }
  });
  return out.sort((a, b) => a.level - b.level);
}

function profileFor(spec) {
  return opponentProfiles().find((p) => p.spec === spec) || { spec, name: "AI", level: 2, blurb: "", tech: spec };
}

const dots = (lvl) => "●".repeat(lvl) + "○".repeat(4 - lvl);

function rules() {
  const r = (state && state.game_rules) || {};
  return { travel: r.travel_pts_per_radius || 10, hint: r.hint_penalty || 30 };
}

function walkPts(dist) {
  return Math.round((rules().travel * dist) / Math.max(state.scene_radius || 1, 1e-6));
}

function liveScore() {
  if (!state) return 0;
  return Math.round(Number(state.game_score || 0)) - rules().hint * hints;
}

function ghostScoreAt(n) {
  if (!ghost || !ghost.score_curve.length) return 0;
  return ghost.score_curve[clamp(n, 1, ghost.score_curve.length) - 1];
}

function hintShown() {
  return !!state && hintedShots.has(state.captured_count);
}

function hintIdx() {
  if (!ghost || !hintShown()) return -1;
  const i = ghost.captured_indices[state.captured_count];
  return i === undefined ? -1 : i;
}

function bestKey() {
  return "viewfinder.best.v2." + (state ? state.scene_name + "." + gameBudget : "");
}
function readBest() {
  try { const v = localStorage.getItem(bestKey()); return v === null ? null : Number(v); } catch (_) { return null; }
}
function writeBest(v) {
  try { localStorage.setItem(bestKey(), String(v)); } catch (_) { /* storage unavailable */ }
}

function showToast(text, neg) {
  el.toast.textContent = text;
  el.toast.classList.toggle("neg", !!neg);
  el.toast.classList.remove("show");
  void el.toast.offsetWidth;
  el.toast.classList.add("show");
}

function setTip(text, nudge) {
  el.tip.textContent = text;
  el.tip.classList.toggle("nudge", !!nudge);
}
const DEFAULT_TIP = "Click an orange ring to take a photo · drag to look around";

function enterGame() {
  play = true;
  if (stream) stopCamera();
  stopAuto();
  document.body.classList.add("play");
  try { history.replaceState(null, "", location.pathname); } catch (_) { /* ignore */ }
  Object.assign(view, GAME_VIEW);
  render();
  openIntro();
}

function exitGame() {
  play = false;
  ghost = null;
  match = null;
  if (el.intro.open) el.intro.close();
  if (el.results.open) el.results.close();
  document.body.classList.remove("play");
  try { history.replaceState(null, "", "?mode=research"); } catch (_) { /* ignore */ }
  Object.assign(view, HOME_VIEW);
  run("/api/reset", { policy: el.policy.value });
}

function openIntro() {
  const profiles = opponentProfiles();
  if (!chosenOpp || !profiles.some((p) => p.spec === chosenOpp)) {
    const def = profiles.find((p) => p.spec === "coverage") || profiles[Math.floor(profiles.length / 2)];
    chosenOpp = def ? def.spec : null;
  }
  el.introBudget.textContent = gameBudget + " photos";
  renderScenePick();
  document.querySelectorAll(".budget-pick [data-budget]").forEach((b) => {
    b.setAttribute("aria-pressed", String(Number(b.dataset.budget) === gameBudget));
  });
  el.opps.replaceChildren(...profiles.map((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "opp";
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(p.spec === chosenOpp));
    b.dataset.spec = p.spec;
    b.innerHTML = '<span class="n"><span></span><span class="lvl-dots"></span></span><span class="b"></span><span class="t"></span>';
    b.querySelector(".n span").textContent = p.name;
    b.querySelector(".lvl-dots").textContent = dots(p.level);
    b.querySelector(".lvl-dots").title = LEVELS[p.level];
    b.querySelector(".b").textContent = LEVELS[p.level] + ". " + p.blurb;
    b.querySelector(".t").remove();
    b.title = p.tech;
    b.addEventListener("click", () => {
      chosenOpp = p.spec;
      el.opps.querySelectorAll(".opp").forEach((x) => x.setAttribute("aria-checked", String(x.dataset.spec === chosenOpp)));
      if (!ghost || match) render();
    });
    b.addEventListener("dblclick", () => { chosenOpp = p.spec; startRound(false); });
    return b;
  }));
  render();
  const best = readBest();
  el.introBest.textContent = best === null ? "" : "Your best on this scene: " + best + " pts";
  if (el.results.open) el.results.close();
  if (!el.intro.open) el.intro.showModal();
  const sel = el.opps.querySelector('[aria-checked="true"]');
  (sel || el.introStart).focus();
}

async function startRound(sameSeed) {
  if (busy) return;
  if (el.intro.open) el.intro.close();
  if (el.results.open) el.results.close();
  if (el.splat3d.open) el.splat3d.close();
  const opp = chosenOpp || el.policy.value;
  const prof = profileFor(opp);
  const seed = sameSeed && state ? state.seed : Math.floor(Math.random() * 1e6);
  pendingOpp = prof.name;
  $("readyNote").hidden = true;
  render();
  setBusy(true, prof.name + " is taking its " + gameBudget + " photos…", "Then it’s your turn on the exact same scene");
  setNote("");
  try {
    const res = await api("/api/round", { opponent: opp, budget: gameBudget, seed });
    pendingOpp = null;
    ghost = res.ghost;
    state = res.state;
    match = null;
    hints = 0;
    hintedShots = new Set();
    lastShot = null;
    Object.assign(view, GAME_VIEW);
  } catch (err) {
    setNote(err.message);
  } finally {
    setBusy(false);
  }
  render();
  if (ghost) {
    showToast("Your turn!");
    setTip(DEFAULT_TIP);
  }
}

async function takePhoto(idx) {
  const before = state;
  const scoreBefore = liveScore();
  setTip(DEFAULT_TIP);
  setBusy(true, "Developing photo " + (before.captured_count + 1) + "…", "Updating your 3D model");
  setNote("");
  try {
    state = await api("/api/step", { candidate_index: idx });
  } catch (err) {
    setNote(err.message);
    setBusy(false);
    return;
  }
  setBusy(false);
  const h = state.history[state.history.length - 1];
  const prev = state.history[state.history.length - 2];
  const walk = walkPts(h.travel_m);
  const total = liveScore() - scoreBefore;   // exactly what the scoreboard moved by
  lastShot = { n: state.captured_count, gain: total + walk, walk, total };
  render();
  showToast((lastShot.total >= 0 ? "+" : "−") + Math.abs(lastShot.total) + " pts", lastShot.total < 0);
  if (state.done) finishMatch();
}

async function finishMatch() {
  if (match) return;
  setBusy(true, "Scoring the round…", "Comparing both 3D models to the real photo");
  try {
    const res = await api("/api/match", { opponent: ghost ? ghost.policy_spec : (chosenOpp || el.policy.value), hints });
    match = res.match;
    state = res.state;
  } catch (err) {
    setNote(err.message);
  } finally {
    setBusy(false);
  }
  render();
  if (match) showResults();
}

function placePreviews() {
  const host = play ? el.gameShots : el.side;
  if (el.previews.parentElement !== host) host.appendChild(el.previews);
}

function renderGame() {
  const n = state.captured_count || 0;
  const budget = state.budget || gameBudget;
  const prof = profileFor(ghost && !el.intro.open ? ghost.policy_spec : chosenOpp || el.policy.value);
  el.oppName.textContent = prof.name;
  el.oppDots.textContent = dots(prof.level);
  el.aiWho.textContent = prof.name;
  el.legendAiName.textContent = prof.name + "\u2019s path";
  el.meta.textContent = "Photo duel · " + (state.scene_name || "");

  const you = match ? match.player.score : liveScore();
  const ai = match ? match.opponent.score : ghost ? ghostScoreAt(n) : 0;
  const scale = Math.max(Math.abs(you), Math.abs(ai), 100) * 1.1;
  el.youPts.textContent = String(you);
  el.aiPts.textContent = String(ai);
  el.youBar.style.width = (100 * Math.max(0, you) / scale).toFixed(1) + "%";
  el.aiBar.style.width = (100 * Math.max(0, ai) / scale).toFixed(1) + "%";
  const diff = Math.abs(you - ai);
  const after = match ? "final score" : "after " + n + " photo" + (n === 1 ? "" : "s") + " each";
  if (pendingOpp) {
    el.raceNote.textContent = pendingOpp + " is playing this scene first\u2026";
  } else if (!ghost) {
    el.raceNote.textContent = "Start a round to race an AI opponent.";
  } else if (n <= 1 && !match) {
    el.raceNote.textContent = "Both of you start from the same first photo. Points are compared after the same number of photos.";
  } else if (you === ai) {
    el.raceNote.innerHTML = "<b>Tied</b> — " + after + ".";
  } else {
    el.raceNote.innerHTML = "";
    const b = document.createElement("b");
    b.textContent = you > ai ? "You lead by " + diff : prof.name + " leads by " + diff;
    el.raceNote.append(b, " — " + after + ".");
  }

  if (pendingOpp) {
    el.promptLabel.textContent = "Get ready";
    el.prompt.textContent = pendingOpp + " is taking its photos. Your turn starts in a moment.";
  } else if (!ghost) {
    el.promptLabel.textContent = "Photo duel";
    el.prompt.textContent = "Press “New round” to pick an opponent and start.";
  } else if (match) {
    el.promptLabel.textContent = "Round over";
    el.prompt.textContent = match.winner === "player"
      ? "You won by " + Math.abs(match.player.score - match.opponent.score) + " points!"
      : match.winner === "opponent"
        ? prof.name + " won by " + Math.abs(match.player.score - match.opponent.score) + " points."
        : "It’s a tie!";
  } else if (state.done) {
    el.promptLabel.textContent = "All photos taken";
    el.prompt.textContent = "Scoring…";
  } else {
    el.promptLabel.textContent = "Photo " + (n + 1) + " of " + budget;
    const hi = hintIdx();
    el.prompt.textContent = hi >= 0
      ? prof.name + " took photo " + (n + 1) + " from the highlighted orange camera."
      : n <= 1
        ? "Your first photo is already taken (dark camera). Click an orange ring to take the next one."
        : "Click an orange ring to take your next photo.";
  }

  el.shotLine.hidden = !lastShot || !!match;
  el.shotWhy.hidden = true;
  if (lastShot && !match) {
    const sign = (v) => (v >= 0 ? "+" : "−") + Math.abs(v);
    el.shotLine.innerHTML = "";
    const b = document.createElement("b");
    b.textContent = sign(lastShot.total) + " pts";
    el.shotLine.append("Last photo: " + sign(lastShot.gain) + " sharper, −" + lastShot.walk + " walking = ", b);
    let why = "";
    if (lastShot.gain < -5) why = "That photo made the goal view a little worse. New angles can confuse the model at first; it often recovers as you add more views.";
    else if (Math.abs(lastShot.gain) <= 5) why = "That photo barely changed the goal view. Points come from how the scene looks from the goal camera, so spots that see the same parts of the scene help most.";
    else if (lastShot.walk > lastShot.gain) why = "Long walk! Spots near your last photo cost fewer walking points.";
    if (why) { el.shotWhy.textContent = why; el.shotWhy.hidden = false; }
  }

  const pips = [];
  for (let i = 1; i <= budget; i++) {
    const p = document.createElement("i");
    if (i <= n) p.className = "on";
    pips.push(p);
  }
  el.pips.replaceChildren(...pips);

  el.legendAi.hidden = !match;
  el.legendHint.hidden = hintIdx() < 0;
  el.hint.textContent = "Peek at " + prof.name + " −" + rules().hint;
  el.hint.hidden = !!match || prof.level <= 1;
  el.resultsBtn.hidden = !match;
  el.splatBtn.hidden = !(match && match.has_splats);
  el.newBtn.className = match ? "primary" : "";
  el.newBtn.textContent = match ? "Next round" : "New round";
  if (match) setTip("Solid line: your path · dashed orange: " + prof.name + "’s path");
}

function renderHd(m, prof) {
  const box = $("resHd");
  const btn = $("resHdBtn");
  btn.hidden = !!m.hd;
  const hd = m.hd;
  $("resPlayer").closest("figure").querySelector("figcaption").textContent = hd ? "Your final HD splat" : "Your 3D model";
  $("resOppCap").textContent = prof.name + (hd ? "’s final HD splat" : "’s 3D model");
  if (!hd) { if (!btn.disabled) box.replaceChildren(); return; }
  const rows = [["You", hd.player], [prof.name, hd.opponent]].filter(([, x]) => x).map(([who, x]) => {
    const row = document.createElement("div");
    row.className = "hd-row";
    const b = document.createElement("b"); b.textContent = who;
    const badge = document.createElement("span");
    badge.className = "hd-badge" + (x.usable ? " ok" : "");
    badge.textContent = x.usable ? "Usable splat" : "Not usable yet";
    const stats = document.createElement("span");
    stats.textContent = x.photos + " photos · " + x.quality_pct + "% of best possible · " +
      x.psnr.toFixed(1) + " dB · SSIM " + x.ssim.toFixed(3) + " · worst angle " + x.worst_psnr.toFixed(1) + " dB";
    row.append(b, badge, stats);
    if (!x.usable && x.reasons && x.reasons.length) {
      const why = document.createElement("small");
      why.textContent = "Why: " + x.reasons.join("; ") + ".";
      row.appendChild(why);
    }
    return row;
  });
  const foot = document.createElement("small");
  foot.className = "res-note";
  foot.style.padding = "0";
  if (hd.ceiling) {
    foot.textContent = "“Best possible” is this scene rebuilt from all " + "its photos (" + hd.ceiling.psnr.toFixed(1) +
      " dB, SSIM " + hd.ceiling.ssim.toFixed(3) + "). Scores are measured on held-out photos neither side took.";
  }
  box.replaceChildren(...rows, foot);
}

async function buildHd() {
  if (!match || busy) return;
  const btn = $("resHdBtn");
  btn.disabled = true;
  const box = $("resHd");
  const p = document.createElement("div");
  p.className = "hd-row";
  p.textContent = "Building final 3D models from each side’s photos… this takes about half a minute.";
  box.replaceChildren(p);
  try {
    const res = await api("/api/hd", {});
    match = res.match;
    splat.loadedFor = null;
    showResults();
  } catch (err) {
    p.textContent = "Could not build HD splats: " + err.message;
  } finally {
    btn.disabled = false;
  }
}

function showResults() {
  const m = match;
  const you = m.player;
  const ai = m.opponent;
  const prof = profileFor(ai.policy_spec);
  const diff = Math.abs(you.score - ai.score);
  const title = $("resTitle");
  title.className = m.winner === "player" ? "win" : "";
  title.textContent = m.winner === "player"
    ? "You win! You beat " + prof.name + " by " + diff + " points."
    : m.winner === "opponent"
      ? prof.name + " wins by " + diff + " points."
      : "A perfect tie!";
  $("resLabel").textContent = "Round over · " + m.scene_name + " · " + m.budget + " photos each";
  const vs = $("resVersus");
  vs.innerHTML = "";
  const s1 = document.createElement("span"); s1.className = "s"; s1.textContent = String(you.score);
  const w1 = document.createElement("span"); w1.className = "w"; w1.textContent = "You";
  const d = document.createElement("span"); d.className = "dash"; d.textContent = "vs";
  const s2 = document.createElement("span"); s2.className = "s"; s2.textContent = String(ai.score);
  const w2 = document.createElement("span"); w2.className = "w"; w2.textContent = prof.name + " (" + LEVELS[prof.level] + ")";
  vs.append(s1, w1, d, s2, w2);

  $("resOppHead").textContent = prof.name;
  $("resOppCap").textContent = prof.name + "’s 3D model";
  const q = "?m=" + m.match_id;
  $("resPlayer").src = "/api/match/player.png" + q;
  $("resOpponent").src = "/api/match/opponent.png" + q;
  $("resTruthFig").hidden = !truthOk;
  if (truthOk) $("resTruth").src = truthUrl();

  const sharp = (x) => Math.round(100 * (x.psnr - x.start_psnr));
  const walk = (x) => Math.round(m.travel_pts_per_radius * x.travel_norm);
  const rows = [
    ["Sharpness gained", "how much closer to the real photo", sharp(you), sharp(ai), (v) => (v >= 0 ? "+" : "−") + Math.abs(v), true],
    ["Walking", "distance " + you.total_travel_m.toFixed(1) + " vs " + ai.total_travel_m.toFixed(1), walk(you), walk(ai), (v) => "−" + v, false],
    ["Peeks at the AI", you.hints + " used", you.hints * m.hint_penalty, 0, (v) => (v ? "−" + v : "—"), false, "nomark"],
    ["Total", "", you.score, ai.score, (v) => String(v), true, "total"],
  ];
  $("resBody").replaceChildren(...rows.map(([k, sub, a, b, fmt, higher, cls]) => {
    const tr = document.createElement("tr");
    if (cls) tr.className = cls;
    const th = document.createElement("th");
    th.textContent = k;
    if (sub) { const s = document.createElement("small"); s.textContent = sub; th.appendChild(s); }
    tr.appendChild(th);
    const better = a === b ? 0 : (a > b) === higher ? 1 : 2;
    [a, b].forEach((v, i) => {
      const td = document.createElement("td");
      td.textContent = fmt(v);
      if (better === i + 1 && cls !== "nomark") { const w = document.createElement("span"); w.className = "win"; w.textContent = "✓"; td.appendChild(w); }
      tr.appendChild(td);
    });
    return tr;
  }));

  const prev = readBest();
  let note;
  if (prev === null || you.score > prev) {
    writeBest(you.score);
    note = prev === null ? "First score on this scene." : "New personal best! (was " + prev + ")";
  } else {
    note = "Your best on this scene: " + prev + ".";
  }
  $("resNote").textContent = note + " Sharpness is measured pixel by pixel against the real photo, so a model can look smeary and still score well if its colors are in the right places.";
  $("resSaved").textContent = m.saved_to
    ? "Your round was saved to help train future AI players."
    : "";
  $("res3d").hidden = !m.has_splats;
  renderHd(m, prof);
  if (el.splat3d.open) el.splat3d.close();
  if (!el.results.open) el.results.showModal();
  $("resNew").focus();
}

el.play.addEventListener("click", enterGame);
el.research.addEventListener("click", exitGame);
el.opp.addEventListener("click", openIntro);
el.newBtn.addEventListener("click", () => (match ? startRound(false) : openIntro()));
el.resultsBtn.addEventListener("click", () => { if (match) showResults(); });
el.introStart.addEventListener("click", () => startRound(false));
document.querySelectorAll(".budget-pick [data-budget]").forEach((b) => {
  b.addEventListener("click", () => {
    gameBudget = Number(b.dataset.budget);
    try { localStorage.setItem("viewfinder.budget", String(gameBudget)); } catch (_) { /* ignore */ }
    el.introBudget.textContent = gameBudget + " photos";
    document.querySelectorAll(".budget-pick [data-budget]").forEach((x) => {
      x.setAttribute("aria-pressed", String(x === b));
    });
    const best = readBest();
    el.introBest.textContent = best === null ? "" : "Your best on this scene: " + best + " pts";
  });
});
el.hint.addEventListener("click", () => {
  if (!state || state.done || hintShown() || !ghost) return;
  hintedShots.add(state.captured_count);
  hints += 1;
  showToast("−" + rules().hint + " pts", true);
  render();
});
$("resClose").addEventListener("click", () => el.results.close());
$("resSame").addEventListener("click", () => startRound(true));
$("resNew").addEventListener("click", () => startRound(false));
$("resOpp").addEventListener("click", openIntro);

el.auto.addEventListener("click", () => {
  if (autoOn) stopAuto();
  else autoLoop();
});

async function autoLoop() {
  autoOn = true;
  el.auto.textContent = "Stop";
  el.auto.setAttribute("aria-pressed", "true");
  updateControls();
  while (autoOn && state && !state.done) {
    const ok = await run("/api/step", { mode: "follow_coach" });
    if (!ok) break;
    await sleep(state.backend === "perf-gs" ? 100 : 300);
  }
  stopAuto();
}

function stopAuto() {
  autoOn = false;
  el.auto.textContent = "Auto";
  el.auto.setAttribute("aria-pressed", "false");
  updateControls();
}

// ---------------------------------------------------------------- phone camera

el.camera.addEventListener("click", async () => {
  if (stream) {
    stopCamera();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setNote("Camera access needs HTTPS or localhost.");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
  } catch (err) {
    stream = null;
    setNote("Camera unavailable: " + err.message);
    return;
  }
  el.video.srcObject = stream;
  el.stage.classList.add("camera-on");
  el.camera.setAttribute("aria-pressed", "true");
  setNote("");
  if (window.DeviceOrientationEvent) {
    if (typeof DeviceOrientationEvent.requestPermission === "function") {
      try { await DeviceOrientationEvent.requestPermission(); } catch (_) { /* denied */ }
    }
    window.addEventListener("deviceorientation", onOrientation);
  }
});

function onOrientation(ev) {
  if (ev.alpha === null && ev.beta === null) return;
  orient = { alpha: ev.alpha || 0, beta: ev.beta || 30, active: true };
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  el.video.srcObject = null;
  window.removeEventListener("deviceorientation", onOrientation);
  orient = { alpha: 0, beta: 30, active: false };
  el.stage.classList.remove("camera-on");
  el.camera.setAttribute("aria-pressed", "false");
  requestDraw();
}

function devicePose() {
  const c = state.scene_center || [0, 0, 0];
  const r = state.scene_radius || 2.5;
  const az = (orient.alpha * Math.PI) / 180;
  const elev = (clamp(orient.beta, 5, 75) * Math.PI) / 180;
  const p = [
    c[0] + r * Math.cos(elev) * Math.cos(az),
    c[1] + r * Math.sin(elev),
    c[2] + r * Math.cos(elev) * Math.sin(az),
  ];
  const f = normalize([c[0] - p[0], c[1] - p[1], c[2] - p[2]]);
  return { position: p, forward: f };
}

// ---------------------------------------------------------------- render

function render() {
  if (!state) return;
  syncPolicies();
  syncScenes();
  placePreviews();
  if (play) renderGame();

  const n = state.captured_count || 0;
  const budget = state.budget || 0;
  if (!play) {
    el.counter.textContent = n + " / " + budget;
    el.meta.textContent = [state.scene_name, state.backend].filter(Boolean).join(" \u00b7 ");
    const rec = state.recommendation;
    if (state.done || !rec) {
      el.promptLabel.textContent = "Done";
      el.prompt.textContent = "All " + n + " shots captured.";
    } else {
      el.promptLabel.textContent = "Next";
      el.prompt.textContent = String(rec.instruction_text || "").split(" \u2014 ")[0];
    }
    const psnr = Number(state.psnr || 0);
    const dPsnr = Number(state.delta_psnr || 0);
    el.psnr.textContent = psnr.toFixed(2);
    el.delta.textContent = n > 1 ? (dPsnr >= 0 ? "+" : "\u2212") + Math.abs(dPsnr).toFixed(2) : "";
    el.ssim.textContent = Number(state.ssim || 0).toFixed(3);
    el.travel.textContent = Number(state.total_travel_m || 0).toFixed(2);
  }

  const v = state.state_version || 0;
  if (v !== shownVersion) {
    shownVersion = v;
    swapImage(el.witness, "/api/render/witness.png?v=" + v);
    if (!play) swapImage(el.target, "/api/render/target.png?v=" + v);
  }
  if (play && truthOk && el.truth.getAttribute("src") !== truthUrl()) {
    el.truth.onerror = () => { truthOk = false; el.truthFig.hidden = true; };
    el.truth.src = truthUrl();
  }

  updateControls();
  if (!play) drawSpark();
  requestDraw();
}

function swapImage(img, url) {
  const next = new Image();
  img.dataset.pending = url;
  next.onload = () => {
    if (img.dataset.pending === url) img.src = url;
  };
  next.src = url;
}

function syncPolicies() {
  const specs = state.available_policies || [];
  const labels = state.policy_labels || {};
  const current = Array.from(el.policy.options);
  const changed =
    current.length !== specs.length ||
    current.some((o, i) => o.value !== specs[i] || o.textContent !== (labels[specs[i]] || specs[i]));
  if (changed) {
    el.policy.replaceChildren(...specs.map((spec) => {
      const opt = document.createElement("option");
      opt.value = spec;
      opt.textContent = labels[spec] || spec;
      return opt;
    }));
  }
  const active = state.policy_spec || state.policy_name;
  if (specs.includes(active)) el.policy.value = active;
}

// ---------------------------------------------------------------- canvas helpers

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const W = Math.round(w * dpr);
  const H = Math.round(h * dpr);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawSpark() {
  if (!el.spark.clientWidth) return;
  const { ctx, w, h } = fitCanvas(el.spark);
  const vals = ((state && state.history) || []).map((x) => Number(x.psnr) || 0);
  if (vals.length < 2) return;
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  if (hi - lo < 0.5) {
    const mid = (hi + lo) / 2;
    lo = mid - 0.25;
    hi = mid + 0.25;
  }
  const pad = 3;
  const x = (i) => pad + (i / (vals.length - 1)) * (w - 2 * pad);
  const y = (val) => h - pad - ((val - lo) / (hi - lo)) * (h - 2 * pad);
  ctx.strokeStyle = colors.accent;
  ctx.lineWidth = 1.25;
  ctx.lineJoin = "round";
  ctx.beginPath();
  vals.forEach((val, i) => (i ? ctx.lineTo(x(i), y(val)) : ctx.moveTo(x(i), y(val))));
  ctx.stroke();
  ctx.fillStyle = colors.accent;
  ctx.beginPath();
  ctx.arc(x(vals.length - 1), y(vals[vals.length - 1]), 2, 0, Math.PI * 2);
  ctx.fill();
}

// ---------------------------------------------------------------- 3D view

function normalize(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

// Real scenes store "up" as -Y; without this the whole scene is drawn upside down.
function worldUpSign() {
  const wc = state && state.witness_camera;
  return wc && wc.up && wc.up[1] < 0 ? -1 : 1;
}

function makeCamera(w, h) {
  const cp = Math.cos(view.pitch);
  const us = worldUpSign();
  const eye = [view.dist * cp * Math.sin(view.yaw), us * view.dist * Math.sin(view.pitch), view.dist * cp * Math.cos(view.yaw)];
  const fwd = normalize([-eye[0], -eye[1], -eye[2]]);
  const right = normalize(cross(fwd, [0, us, 0]));
  const up = cross(right, fwd);
  const focal = Math.min(w, h) * 0.95;
  const cx = w / 2;
  const cy = h / 2;
  return (p) => {
    const rx = p[0] - eye[0], ry = p[1] - eye[1], rz = p[2] - eye[2];
    const z = rx * fwd[0] + ry * fwd[1] + rz * fwd[2];
    if (z <= 0.08) return null;
    const x = rx * right[0] + ry * right[1] + rz * right[2];
    const y = rx * up[0] + ry * up[1] + rz * up[2];
    return { x: cx + (x / z) * focal, y: cy - (y / z) * focal, z };
  };
}

function toScene(pos) {
  const c = state.scene_center || [0, 0, 0];
  const r = Math.max(state.scene_radius || 1, 1e-4);
  return [(pos[0] - c[0]) / r, (pos[1] - c[1]) / r, (pos[2] - c[2]) / r];
}

function drawFrustum(ctx, project, pos, dir, opt) {
  const f = normalize(dir);
  const r = normalize(cross(f, Math.abs(f[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
  const u = cross(r, f);
  const s = opt.size;
  const hw = s * 0.62;
  const hh = s * 0.42;
  const base = [pos[0] + f[0] * s, pos[1] + f[1] * s, pos[2] + f[2] * s];
  const corner = (a, b) => [
    base[0] + r[0] * hw * a + u[0] * hh * b,
    base[1] + r[1] * hw * a + u[1] * hh * b,
    base[2] + r[2] * hw * a + u[2] * hh * b,
  ];
  const tip = project(pos);
  const cs = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)].map(project);
  if (!tip || cs.some((p) => !p)) return tip;

  ctx.save();
  ctx.strokeStyle = opt.color;
  ctx.lineWidth = opt.width || 1;
  if (opt.dashed) ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(cs[0].x, cs[0].y);
  for (let i = 1; i < 4; i++) ctx.lineTo(cs[i].x, cs[i].y);
  ctx.closePath();
  if (opt.fill) {
    ctx.globalAlpha = opt.fill;
    ctx.fillStyle = opt.color;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
  for (let i = 0; i < 4; i++) {
    ctx.moveTo(tip.x, tip.y);
    ctx.lineTo(cs[i].x, cs[i].y);
  }
  ctx.stroke();
  ctx.restore();
  return tip;
}

let drawQueued = false;
function requestDraw() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => {
    drawQueued = false;
    drawOrbit();
  });
}

function drawOrbit() {
  if (!el.orbit.clientWidth) return;
  const { ctx, w, h } = fitCanvas(el.orbit);
  const project = makeCamera(w, h);

  if (points.length) {
    const proj = [];
    for (const p of points) {
      if (play && p[0] * p[0] + p[1] * p[1] + p[2] * p[2] > 1.6) continue;
      const s = project(p);
      if (s) proj.push([s.x, s.y, s.z, p[3], p[4], p[5]]);
    }
    proj.sort((a, b) => b[2] - a[2]);
    for (const q of proj) {
      const size = clamp(4.2 / q[2], 1, 2.4);
      ctx.fillStyle = "rgb(" + Math.round(q[3] * 255) + "," + Math.round(q[4] * 255) + "," + Math.round(q[5] * 255) + ")";
      ctx.fillRect(q[0] - size / 2, q[1] - size / 2, size, size);
    }
  }

  hits = [];
  if (!state) return;
  if (play) { drawGame(ctx, project); return; }
  const captured = new Set(state.captured_indices || []);
  const rec = state.recommendation;
  const recIdx = rec ? rec.candidate_index : -1;
  const cands = state.candidates || [];

  // Path through captured positions.
  const hist = state.history || [];
  if (hist.length > 1) {
    ctx.strokeStyle = colors.ink3;
    ctx.lineWidth = 1;
    ctx.beginPath();
    let started = false;
    for (const item of hist) {
      const p = project(toScene(item.position));
      if (!p) continue;
      if (started) ctx.lineTo(p.x, p.y);
      else { ctx.moveTo(p.x, p.y); started = true; }
    }
    ctx.stroke();
  }

  for (const c of cands) {
    const pos = toScene(c.position);
    if (captured.has(c.index)) {
      drawFrustum(ctx, project, pos, c.forward, { color: colors.ink2, size: 0.09 });
    } else if (c.index !== recIdx) {
      const p = project(pos);
      if (!p) continue;
      hits.push({ idx: c.index, x: p.x, y: p.y });
      ctx.fillStyle = colors.ink3;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.75, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const wc = state.witness_camera;
  if (wc && wc.position) {
    const p = drawFrustum(ctx, project, toScene(wc.position), wc.forward, { color: colors.ink2, size: 0.1, dashed: true });
    if (p) {
      ctx.fillStyle = colors.ink2;
      ctx.font = "11px " + getComputedStyle(document.body).fontFamily;
      ctx.fillText("held-out", p.x + 8, p.y - 6);
    }
  }

  let cur = null;
  if (state.current_pose && state.current_pose.position) {
    cur = toScene(state.current_pose.position);
    drawFrustum(ctx, project, cur, state.current_pose.forward, { color: colors.ink, size: 0.12, width: 1.5, fill: 0.08 });
  }

  if (rec && rec.target_position) {
    const tgt = toScene(rec.target_position);
    const cand = cands.find((c) => c.index === recIdx);
    const dir = cand ? cand.forward : normalize([-tgt[0], -tgt[1], -tgt[2]]);
    const pt = drawFrustum(ctx, project, tgt, dir, { color: colors.accent, size: 0.12, width: 1.5, fill: 0.15 });
    if (pt) hits.push({ idx: recIdx, x: pt.x, y: pt.y });
    const pc = cur && project(cur);
    if (pt && pc) {
      ctx.save();
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(pc.x, pc.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
      ctx.restore();
    }
  }
}

function drawPath(ctx, project, hist, opt) {
  if (!hist || hist.length < 2) return;
  ctx.save();
  ctx.strokeStyle = opt.color;
  ctx.lineWidth = opt.width;
  if (opt.dashed) ctx.setLineDash([6, 5]);
  ctx.beginPath();
  let started = false;
  for (const item of hist) {
    const p = project(toScene(item.position));
    if (!p) continue;
    if (started) ctx.lineTo(p.x, p.y);
    else { ctx.moveTo(p.x, p.y); started = true; }
  }
  ctx.stroke();
  ctx.restore();
}

function drawGame(ctx, project) {
  const cands = state.candidates || [];
  const byIdx = new Map(cands.map((c) => [c.index, c]));
  const hist = state.history || [];
  const mine = new Map();
  hist.forEach((h, i) => { if (!mine.has(h.candidate_index)) mine.set(h.candidate_index, i + 1); });
  const hi = hintIdx();
  const font = getComputedStyle(document.body).fontFamily;

  if (match) drawPath(ctx, project, match.opponent.history, { color: colors.accent, width: 2, dashed: true });
  drawPath(ctx, project, hist, { color: colors.ink, width: 2 });

  const wc = state.witness_camera;
  if (wc && wc.position) {
    const p = drawFrustum(ctx, project, toScene(wc.position), wc.forward, { color: colors.ink2, size: 0.11, dashed: true });
    if (p) {
      ctx.fillStyle = colors.ink2;
      ctx.font = "600 11px " + font;
      ctx.fillText("goal", p.x + 9, p.y - 7);
    }
  }

  const canShoot = !!ghost && !match && !state.done;
  for (const c of cands) {
    if (mine.has(c.index)) continue;
    const p = project(toScene(c.position));
    if (!p) continue;
    if (canShoot) hits.push({ idx: c.index, x: p.x, y: p.y });
    const hot = canShoot && c.index === hoverIdx;
    if (c.index === hi) continue;
    ctx.save();
    ctx.globalAlpha = !canShoot ? 0.35 : hi >= 0 && !hot ? 0.3 : 1;
    ctx.fillStyle = hot ? colors.accent : colors.bg;
    ctx.strokeStyle = colors.accent;
    ctx.lineWidth = hot ? 2.5 : 1.75;
    ctx.beginPath();
    ctx.arc(p.x, p.y, hot ? 7 : cands.length > 80 ? 3.5 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  if (match) {
    ctx.save();
    ctx.fillStyle = colors.accent;
    for (const h of match.opponent.history) {
      const p = project(toScene(h.position));
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  ctx.font = "600 11px " + font;
  for (const [idx, num] of mine) {
    const c = byIdx.get(idx);
    if (!c) continue;
    const isCur = num === mine.size || (hist.length && hist[hist.length - 1].candidate_index === idx);
    const tip = drawFrustum(ctx, project, toScene(c.position), c.forward, {
      color: colors.ink, size: isCur ? 0.13 : 0.09, width: isCur ? 2 : 1.25, fill: isCur ? 0.25 : 0.12,
    });
    if (tip) {
      ctx.fillStyle = colors.ink;
      ctx.fillText(String(num), tip.x - 12, tip.y - 6);
    }
  }

  if (hi >= 0 && byIdx.has(hi)) {
    const c = byIdx.get(hi);
    const tip = drawFrustum(ctx, project, toScene(c.position), c.forward, { color: colors.accent, size: 0.16, width: 2.5, fill: 0.35 });
    if (tip) {
      if (!mine.has(hi)) hits.push({ idx: hi, x: tip.x, y: tip.y });
      ctx.save();
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(tip.x, tip.y, 16, 0, Math.PI * 2);
      ctx.stroke();
      const label = el.oppName.textContent + "\u2019s pick" + (mine.has(hi) ? " (you already have it)" : "");
      ctx.font = "600 12px " + font;
      const w = ctx.measureText(label).width + 12;
      ctx.fillStyle = colors.accent;
      ctx.fillRect(tip.x + 20, tip.y - 22, w, 20);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, tip.x + 26, tip.y - 8);
      ctx.restore();
    }
  }
}

// ---------------------------------------------------------------- 3D view input

const pointers = new Map();
let drag = null;
let pinch = null;

function pinchDistance() {
  const [a, b] = Array.from(pointers.values());
  return Math.hypot(a.x - b.x, a.y - b.y) || 1;
}

function nearestHit(ev, radius) {
  const rect = el.orbit.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;
  let best = null;
  let bestD = radius;
  for (const hit of hits) {
    const d = Math.hypot(hit.x - x, hit.y - y);
    if (d < bestD) { bestD = d; best = hit; }
  }
  return best;
}

el.orbit.addEventListener("pointerdown", (ev) => {
  el.orbit.setPointerCapture(ev.pointerId);
  pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (pointers.size === 1) {
    drag = { x: ev.clientX, y: ev.clientY, moved: false };
    el.orbit.style.cursor = "grabbing";
  } else if (pointers.size === 2) {
    pinch = { start: pinchDistance(), dist: view.dist };
    if (drag) drag.moved = true;
  }
});

el.orbit.addEventListener("pointermove", (ev) => {
  if (!pointers.has(ev.pointerId)) {
    const h = nearestHit(ev, play ? 16 : 10);
    el.orbit.style.cursor = h ? "pointer" : "grab";
    const idx = h ? h.idx : -1;
    if (idx !== hoverIdx) {
      hoverIdx = idx;
      requestDraw();
      if (play && ghost && !match && state && !state.done) {
        if (idx >= 0) {
          const c = state.candidates.find((x) => x.index === idx);
          const cur = state.current_pose.position;
          const d = Math.hypot(c.position[0] - cur[0], c.position[1] - cur[1], c.position[2] - cur[2]);
          setTip("Click to take a photo here \u00b7 walking costs \u2212" + walkPts(d) + " pts", true);
        } else {
          setTip(DEFAULT_TIP);
        }
      }
    }
    return;
  }
  pointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (pinch && pointers.size >= 2) {
    view.dist = clamp((pinch.dist * pinch.start) / pinchDistance(), 1.1, 6.5);
    requestDraw();
    return;
  }
  if (!drag) return;
  const dx = ev.clientX - drag.x;
  const dy = ev.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
  view.yaw -= dx * 0.008;
  view.pitch = clamp(view.pitch + dy * 0.008, -1.35, 1.35);
  drag.x = ev.clientX;
  drag.y = ev.clientY;
  requestDraw();
});

function endPointer(ev) {
  if (!pointers.has(ev.pointerId)) return;
  pointers.delete(ev.pointerId);
  if (pointers.size < 2) pinch = null;
  if (pointers.size === 1) {
    const [p] = Array.from(pointers.values());
    drag = { x: p.x, y: p.y, moved: true };
    return;
  }
  if (pointers.size === 0) {
    const wasClick = drag && !drag.moved && ev.type === "pointerup";
    drag = null;
    el.orbit.style.cursor = "grab";
    if (wasClick && state && !state.done && !busy && !autoOn) {
      const radius = ev.pointerType === "touch" ? 28 : play ? 18 : 14;
      const hit = nearestHit(ev, radius);
      if (play) {
        if (!ghost) openIntro();
        else if (match) return;
        else if (hit) { hoverIdx = -1; takePhoto(hit.idx); }
        else {
          setTip("Missed \u2014 click right on one of the orange rings", true);
          setTimeout(() => setTip(DEFAULT_TIP), 1800);
        }
      } else if (hit) {
        run("/api/step", { candidate_index: hit.idx });
      }
    }
  }
}
el.orbit.addEventListener("pointerup", endPointer);
el.orbit.addEventListener("pointercancel", endPointer);

el.orbit.addEventListener("wheel", (ev) => {
  ev.preventDefault();
  view.dist = clamp(view.dist * (1 + ev.deltaY * 0.001), 1.1, 6.5);
  requestDraw();
}, { passive: false });

el.orbit.addEventListener("dblclick", () => {
  Object.assign(view, HOME_VIEW);
  requestDraw();
});

// ---------------------------------------------------------------- 3D model comparison (WebGL2 Gaussian splats)

const SPLAT_VS = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D u_data;
uniform vec3 u_eye, u_right, u_up, u_fwd;
uniform vec2 u_viewport;
uniform float u_focal;
in vec2 a_corner;
in float a_index;
out vec4 v_color;
out vec2 v_pos;
void main() {
  int i = int(a_index + 0.5);
  int tx = (i % 680) * 6;
  int ty = i / 680;
  vec4 d0 = texelFetch(u_data, ivec2(tx, ty), 0);
  vec4 d1 = texelFetch(u_data, ivec2(tx + 1, ty), 0);
  vec4 d2 = texelFetch(u_data, ivec2(tx + 2, ty), 0);
  vec4 d3 = texelFetch(u_data, ivec2(tx + 3, ty), 0);
  vec4 d4 = texelFetch(u_data, ivec2(tx + 4, ty), 0);
  vec4 d5 = texelFetch(u_data, ivec2(tx + 5, ty), 0);
  vec3 rel = d0.xyz - u_eye;
  float z = dot(rel, u_fwd);
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
  v_color = vec4(0.0);
  v_pos = vec2(0.0);
  if (z < 0.12) return;
  float x = dot(rel, u_right);
  float y = dot(rel, u_up);
  float c00 = d0.w, c01 = d1.x, c02 = d1.y, c11 = d1.z, c12 = d1.w, c22 = d2.x;
  vec3 t0 = (u_focal / z) * u_right - (u_focal * x / (z * z)) * u_fwd;
  vec3 t1 = (u_focal / z) * u_up - (u_focal * y / (z * z)) * u_fwd;
  vec3 s0 = vec3(c00 * t0.x + c01 * t0.y + c02 * t0.z, c01 * t0.x + c11 * t0.y + c12 * t0.z, c02 * t0.x + c12 * t0.y + c22 * t0.z);
  vec3 s1 = vec3(c00 * t1.x + c01 * t1.y + c02 * t1.z, c01 * t1.x + c11 * t1.y + c12 * t1.z, c02 * t1.x + c12 * t1.y + c22 * t1.z);
  float a = dot(t0, s0) + 0.3;
  float b = dot(t1, s0);
  float d = dot(t1, s1) + 0.3;
  float mid = 0.5 * (a + d);
  float rad = sqrt(max(0.25 * (a - d) * (a - d) + b * b, 1e-8));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.05);
  vec2 v1 = abs(b) < 1e-6 ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(b, l1 - a));
  vec2 major = min(sqrt(2.0 * l1), 1024.0) * v1;
  vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(v1.y, -v1.x);
  vec2 px = vec2(x, y) / z * u_focal + a_corner.x * major + a_corner.y * minor;
  gl_Position = vec4(px / (0.5 * u_viewport), 0.0, 1.0);
  v_pos = a_corner;
  // Degree-1 spherical harmonics: colour shifts with viewing direction, as in the trainer.
  vec3 dir = normalize(rel);
  vec3 rgb = d2.yzw + 0.4886025119029199 * (-dir.y * d3.yzw + dir.z * d4.xyz - dir.x * vec3(d4.w, d5.xy));
  v_color = vec4(clamp(rgb, 0.0, 1.0), d3.x);
}`;

const SPLAT_FS = `#version 300 es
precision highp float;
in vec4 v_color;
in vec2 v_pos;
out vec4 o_color;
void main() {
  float A = -dot(v_pos, v_pos);
  if (A < -4.0) discard;
  float B = exp(A) * v_color.a;
  o_color = vec4(B * v_color.rgb, B);
}`;

function makeSplatViewer(canvas) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl) return null;
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, SPLAT_VS));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, SPLAT_FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);
  const U = {};
  ["u_data", "u_eye", "u_right", "u_up", "u_fwd", "u_viewport", "u_focal"].forEach((n) => { U[n] = gl.getUniformLocation(prog, n); });

  const corner = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, corner);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, -2, 2, 2, 2]), gl.STATIC_DRAW);
  const aCorner = gl.getAttribLocation(prog, "a_corner");
  gl.enableVertexAttribArray(aCorner);
  gl.vertexAttribPointer(aCorner, 2, gl.FLOAT, false, 0, 0);

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, idxBuf);
  const aIndex = gl.getAttribLocation(prog, "a_index");
  gl.enableVertexAttribArray(aIndex);
  gl.vertexAttribPointer(aIndex, 1, gl.FLOAT, false, 0, 0);
  gl.vertexAttribDivisor(aIndex, 1);

  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.uniform1i(U.u_data, 0);
  gl.disable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  const v = { gl, n: 0, pos: null, order: null, depth: null, counts: new Uint32Array(65536) };

  v.setData = (rows) => {
    const n = Math.floor(rows.length / 22);
    v.n = n;
    v.zs = null;
    const h = Math.max(1, Math.ceil(n / 680));
    const data = new Float32Array(4096 * h * 4);
    v.pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const col = i % 680, row = (i - col) / 680;
      data.set(rows.subarray(i * 22, i * 22 + 22), (row * 4096 + col * 6) * 4);
      v.pos[i * 3] = rows[i * 22];
      v.pos[i * 3 + 1] = rows[i * 22 + 1];
      v.pos[i * 3 + 2] = rows[i * 22 + 2];
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 4096, h, 0, gl.RGBA, gl.FLOAT, data);
    v.order = new Float32Array(n);
    v.depth = new Uint16Array(n);
  };

  v.draw = (cam, bg) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const CW = Math.max(2, Math.round(canvas.clientWidth * dpr));
    const CH = Math.max(2, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== CW || canvas.height !== CH) { canvas.width = CW; canvas.height = CH; }
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, CW, CH);
    gl.clearColor(0.16, 0.16, 0.16, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    // An exact camera (the goal camera) is letterboxed to its own aspect ratio.
    let W = CW, H = CH, X0 = 0, Y0 = 0;
    if (cam.aspect) {
      if (CW / CH > cam.aspect) { W = Math.round(CH * cam.aspect); X0 = Math.floor((CW - W) / 2); }
      else { H = Math.round(CW / cam.aspect); Y0 = Math.floor((CH - H) / 2); }
    }
    gl.viewport(X0, Y0, W, H);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(X0, Y0, W, H);
    gl.clearColor(bg[0], bg[1], bg[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const n = v.n;
    if (!n) return;
    // Back-to-front counting sort on view depth.
    const { pos, order, depth, counts } = v;
    const f = cam.fwd, e = cam.eye;
    let lo = Infinity, hi = -Infinity;
    const zs = v.zs || (v.zs = new Float32Array(n));
    for (let i = 0; i < n; i++) {
      const z = (pos[i * 3] - e[0]) * f[0] + (pos[i * 3 + 1] - e[1]) * f[1] + (pos[i * 3 + 2] - e[2]) * f[2];
      zs[i] = z;
      if (z < lo) lo = z;
      if (z > hi) hi = z;
    }
    const k = 65535 / Math.max(hi - lo, 1e-6);
    counts.fill(0);
    for (let i = 0; i < n; i++) { const d = 65535 - Math.floor((zs[i] - lo) * k); depth[i] = d; counts[d]++; }
    let acc = 0;
    for (let i = 0; i < 65536; i++) { const c = counts[i]; counts[i] = acc; acc += c; }
    for (let i = 0; i < n; i++) order[counts[depth[i]]++] = i;
    gl.bindBuffer(gl.ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
    gl.uniform3fv(U.u_eye, cam.eye);
    gl.uniform3fv(U.u_right, cam.right);
    gl.uniform3fv(U.u_up, cam.up);
    gl.uniform3fv(U.u_fwd, cam.fwd);
    gl.uniform2f(U.u_viewport, W, H);
    gl.uniform1f(U.u_focal, cam.ndcFocal ? cam.ndcFocal * W * 0.5 : Math.min(W, H) * 0.95);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
  };
  return v;
}

const splat = { view: { ...GAME_VIEW }, exact: null, you: null, ai: null, loadedFor: -1, queued: false, failed: false };

function splatCamera() {
  if (splat.exact) return splat.exact;
  const sv = splat.view;
  const cp = Math.cos(sv.pitch);
  const us = worldUpSign();
  const eye = [sv.dist * cp * Math.sin(sv.yaw), us * sv.dist * Math.sin(sv.pitch), sv.dist * cp * Math.cos(sv.yaw)];
  const fwd = normalize([-eye[0], -eye[1], -eye[2]]);
  const right = normalize(cross(fwd, [0, us, 0]));
  const up = cross(right, fwd);
  return { eye, fwd, right, up };
}

function drawSplats() {
  if (splat.queued) return;
  splat.queued = true;
  requestAnimationFrame(() => {
    splat.queued = false;
    if (!el.splat3d.open || !splat.you || !splat.ai) return;
    // Black, like the background the models were trained against.
    const cam = splatCamera();
    splat.you.draw(cam, [0, 0, 0]);
    splat.ai.draw(cam, [0, 0, 0]);
  });
}

async function openSplats() {
  if (!match || !match.has_splats) return;
  const prof = profileFor(match.opponent.policy_spec);
  if (el.results.open) el.results.close();
  if (!el.splat3d.open) el.splat3d.showModal();
  const cnt = match.splat_counts || {};
  const fmt = (n) => Number(n || 0).toLocaleString();
  $("splatYouCap").textContent = "Your 3D model · " + match.player.score + " pts · " + fmt(cnt.player) + " splats";
  $("splatAiCap").textContent = prof.name + "’s 3D model · " + match.opponent.score + " pts · " + fmt(cnt.opponent) + " splats";
  const note = $("splatNote");
  try {
    if (!splat.you) {
      splat.you = makeSplatViewer($("splatYou"));
      splat.ai = makeSplatViewer($("splatAi"));
      if (!splat.you || !splat.ai) throw new Error("This browser does not support WebGL2.");
    }
    if (splat.loadedFor !== match.match_id) {
      note.textContent = "Loading both 3D models…";
      const q = "?m=" + match.match_id;
      const [a, b] = await Promise.all(["player", "opponent"].map(async (side) => {
        const res = await fetch("/api/match/" + side + ".splat" + q);
        if (!res.ok) throw new Error("Could not load the " + side + " model.");
        return new Float32Array(await res.arrayBuffer());
      }));
      splat.you.setData(a);
      splat.ai.setData(b);
      splat.loadedFor = match.match_id;
      leaveExact();
      Object.assign(splat.view, GAME_VIEW);
    }
    note.textContent = (match.hd
      ? "These are the final HD splats, fully rebuilt from each side’s " + match.budget + " photos."
      : "These are the quick 3D models each side built while shooting its " + match.budget +
        " photos. Use “Build final HD splats” on the results for the full reconstruction.") +
      " Areas nobody photographed stay foggy or empty.";
    drawSplats();
  } catch (err) {
    note.textContent = err.message;
  }
}

function goalSideView() {
  const wc = state && state.witness_camera;
  if (!wc || !wc.position) return;
  const p = toScene(wc.position);
  const len = Math.hypot(p[0], p[1], p[2]) || 1;
  splat.view.yaw = Math.atan2(p[0], p[2]);
  splat.view.pitch = clamp(Math.asin(clamp((worldUpSign() * p[1]) / len, -1, 1)), -1.35, 1.35);
  splat.view.dist = clamp(len, 0.4, 6.5);
  // With full camera data, show exactly what the goal camera sees (the scored view).
  splat.exact = wc.up && wc.right && wc.ndc_focal
    ? { eye: p, fwd: normalize(wc.forward), right: normalize(wc.right), up: normalize(wc.up), ndcFocal: wc.ndc_focal, aspect: wc.aspect }
    : null;
  $("splatMode").textContent = splat.exact
    ? "Showing exactly what the goal camera sees \u2014 the view that was scored. Drag to fly away."
    : "";
  drawSplats();
}

function leaveExact() {
  if (!splat.exact) return;
  splat.exact = null;
  $("splatMode").textContent = "";
}

["splatYou", "splatAi"].forEach((id) => {
  const c = $(id);
  let last = null;
  c.addEventListener("pointerdown", (ev) => { c.setPointerCapture(ev.pointerId); last = { x: ev.clientX, y: ev.clientY }; });
  c.addEventListener("pointermove", (ev) => {
    if (!last) return;
    leaveExact();
    splat.view.yaw -= (ev.clientX - last.x) * 0.008;
    splat.view.pitch = clamp(splat.view.pitch + (ev.clientY - last.y) * 0.008, -1.35, 1.35);
    last = { x: ev.clientX, y: ev.clientY };
    drawSplats();
  });
  const end = () => { last = null; };
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  c.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    leaveExact();
    splat.view.dist = clamp(splat.view.dist * (1 + ev.deltaY * 0.001), 0.4, 6.5);
    drawSplats();
  }, { passive: false });
  c.addEventListener("dblclick", () => { leaveExact(); Object.assign(splat.view, GAME_VIEW); drawSplats(); });
});
$("splatReset").addEventListener("click", () => { leaveExact(); Object.assign(splat.view, GAME_VIEW); drawSplats(); });
$("splatGoal").addEventListener("click", goalSideView);
$("splatBack").addEventListener("click", () => { el.splat3d.close(); if (match) showResults(); });
$("res3d").addEventListener("click", openSplats);
$("resHdBtn").addEventListener("click", buildHd);
$("readyBtn").addEventListener("click", async () => {
  const btn = $("readyBtn");
  const note = $("readyNote");
  if (busy || btn.disabled) return;
  btn.disabled = true;
  note.hidden = false;
  note.className = "ready-note";
  note.textContent = "Checking with some of your photos left out… about 10 seconds.";
  try {
    const r = await api("/api/ready", {});
    const c = r.check;
    const detail = c ? " (self-check SSIM " + c.cv_ssim.toFixed(2) + ", weakest angle " + c.cv_worst.toFixed(1) + " dB)" : "";
    if (r.done) {
      note.className = "ready-note ok";
      note.textContent = "You can stop: " + r.photos + " photos should give a usable final splat" + detail + ".";
    } else {
      note.textContent = "Keep shooting: " + (r.reasons || []).join("; ") + detail + ".";
    }
  } catch (err) {
    note.textContent = "Check failed: " + err.message;
  } finally {
    btn.disabled = false;
  }
});
el.splatBtn.addEventListener("click", openSplats);
window.addEventListener("resize", () => { if (el.splat3d.open) drawSplats(); });

// ---------------------------------------------------------------- boot

if (window.ResizeObserver) {
  new ResizeObserver(() => { requestDraw(); drawSpark(); }).observe(el.stage);
} else {
  window.addEventListener("resize", () => { requestDraw(); drawSpark(); });
}

if (window.matchMedia) {
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const onScheme = () => { colors = readColors(); requestDraw(); drawSpark(); };
  if (mq.addEventListener) mq.addEventListener("change", onScheme);
}

(async () => {
  try {
    const [s] = await Promise.all([api("/api/state"), loadPoints()]);
    if (ghost) return;  // a round already started while we were loading
    state = s;
    gameBudget = Math.max(2, state.budget || 10);
    try {
      const saved = Number(localStorage.getItem("viewfinder.budget"));
      if ([15, 30, 45, 60].includes(saved)) gameBudget = saved;
    } catch (_) { /* storage unavailable */ }
    if (play) {
      document.body.classList.add("play");
      Object.assign(view, GAME_VIEW);
    }
    render();
    if (play) openIntro();
  } catch (_) {
    el.prompt.textContent = "Could not reach the server.";
  }
})();
</script>
</body>
</html>
"""
