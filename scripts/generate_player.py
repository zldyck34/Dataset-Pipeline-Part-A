from __future__ import annotations

import json
from pathlib import Path

def main() -> None:
    manifest_path = Path("data/dataset_manifest.json")
    if not manifest_path.exists():
        print("Error: data/dataset_manifest.json not found!")
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs_dir = Path("outputs")

    clips_data = []
    for item in manifest:
        clip_name = item["clip"]
        stem = Path(clip_name).stem
        out_file = outputs_dir / f"{stem}.json"
        
        transcript = ""
        words = []
        full_json = {}
        if out_file.exists():
            full_json = json.loads(out_file.read_text(encoding="utf-8"))
            if full_json.get("sentences"):
                transcript = full_json["sentences"][0].get("hi_text", "")
            words = full_json.get("hi_words", [])

        clips_data.append({
            "clip": clip_name,
            "audio_src": f"data/{clip_name}",
            "dataset": item.get("dataset", "unknown"),
            "style": item.get("style", "extempore"),
            "duration": item.get("duration", 0.0),
            "transcript": transcript,
            "words": words,
            "output_json": full_json,
        })

    clips_json_str = json.dumps(clips_data, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Bill Cipher - 100 Clips Audio & Alignment Player</title>
  <style>
    :root {{
      --bg: #0f172a;
      --surface: #1e293b;
      --surface-hover: #334155;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --primary: #38bdf8;
      --primary-hover: #0ea5e9;
      --accent: #f59e0b;
      --accent-bg: rgba(245, 158, 11, 0.15);
      --badge-read: #10b981;
      --badge-extempore: #8b5cf6;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
    }}
    header {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-shrink: 0;
    }}
    header h1 {{
      font-size: 1.25rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    header .stats {{
      font-size: 0.875rem;
      color: var(--text-muted);
      display: flex;
      gap: 16px;
    }}
    .main-container {{
      display: flex;
      flex: 1;
      overflow: hidden;
    }}
    .sidebar {{
      width: 360px;
      border-right: 1px solid var(--border);
      background: rgba(30, 41, 59, 0.6);
      display: flex;
      flex-direction: column;
      flex-shrink: 0;
    }}
    .filters {{
      padding: 12px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .search-box {{
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      color: var(--text);
      font-size: 0.875rem;
      outline: none;
    }}
    .search-box:focus {{
      border-color: var(--primary);
    }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}
    .tab-btn {{
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 0.75rem;
      cursor: pointer;
      font-weight: 500;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{
      color: var(--text);
      background: var(--surface-hover);
    }}
    .tab-btn.active {{
      background: var(--primary);
      color: #0f172a;
      border-color: var(--primary);
      font-weight: 600;
    }}
    .clip-list {{
      flex: 1;
      overflow-y: auto;
      padding: 8px;
    }}
    .clip-item {{
      padding: 10px 12px;
      border-radius: 8px;
      cursor: pointer;
      margin-bottom: 6px;
      background: var(--surface);
      border: 1px solid transparent;
      transition: all 0.15s ease;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    .clip-item:hover {{
      background: var(--surface-hover);
    }}
    .clip-item.active {{
      border-color: var(--primary);
      background: rgba(56, 189, 248, 0.12);
    }}
    .clip-item-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      font-weight: 600;
    }}
    .clip-item-meta {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.75rem;
      color: var(--text-muted);
    }}
    .badge {{
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 0.65rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    .badge-extempore {{ background: rgba(139, 92, 246, 0.2); color: #c4b5fd; }}
    .badge-read {{ background: rgba(16, 185, 129, 0.2); color: #6ee7b7; }}
    .clip-item-preview {{
      font-size: 0.8rem;
      color: var(--text-muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      margin-top: 2px;
    }}
    .content-area {{
      flex: 1;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }}
    .player-card {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}
    .player-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
    }}
    .clip-title-group h2 {{
      font-size: 1.35rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .clip-title-group .meta {{
      font-size: 0.85rem;
      color: var(--text-muted);
      margin-top: 4px;
      display: flex;
      gap: 12px;
    }}
    .nav-buttons {{
      display: flex;
      gap: 8px;
    }}
    .btn {{
      background: var(--surface-hover);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.85rem;
      font-weight: 500;
      transition: all 0.15s ease;
    }}
    .btn:hover {{
      background: var(--primary);
      color: #0f172a;
      border-color: var(--primary);
    }}
    audio {{
      width: 100%;
      height: 48px;
      border-radius: 8px;
      outline: none;
    }}
    .playback-toolbar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.85rem;
      color: var(--text-muted);
    }}
    .speed-pills {{
      display: flex;
      gap: 6px;
      align-items: center;
    }}
    .speed-btn {{
      background: transparent;
      border: 1px solid var(--border);
      color: var(--text-muted);
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.75rem;
      cursor: pointer;
    }}
    .speed-btn.active {{
      background: var(--primary);
      color: #0f172a;
      border-color: var(--primary);
      font-weight: 600;
    }}
    .transcript-view {{
      flex: 1;
      padding: 24px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }}
    .section-title {{
      font-size: 0.875rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
    }}
    .full-text-box {{
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      font-size: 1.25rem;
      line-height: 1.8;
      color: #f1f5f9;
    }}
    .words-container {{
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-content: flex-start;
    }}
    .word-chip {{
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 8px;
      cursor: pointer;
      user-select: none;
      transition: all 0.1s ease;
    }}
    .word-chip:hover {{
      border-color: var(--primary);
      transform: translateY(-1px);
    }}
    .word-chip.active {{
      background: var(--accent);
      color: #0f172a;
      border-color: var(--accent);
      transform: scale(1.05);
      font-weight: 700;
    }}
    .word-chip .word-text {{
      font-size: 1.15rem;
      line-height: 1.3;
    }}
    .word-chip .word-timing {{
      font-size: 0.65rem;
      color: var(--text-muted);
      margin-top: 2px;
    }}
    .word-chip.active .word-timing {{
      color: #1e293b;
      font-weight: 600;
    }}
    .json-tab {{
      margin-top: 10px;
    }}
    pre.json-viewer {{
      background: #090d16;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px;
      font-family: monospace;
      font-size: 0.8rem;
      color: #38bdf8;
      max-height: 250px;
      overflow: auto;
    }}
  </style>
</head>
<body>
  <header>
    <h1>
      <span>Bill Cipher</span>
      <span style="font-size: 0.85rem; font-weight: normal; color: var(--text-muted);">Hindi Audio Pipeline Clip Inspector</span>
    </h1>
    <div class="stats">
      <span>Total: <strong>100</strong> clips</span>
      <span>Duration: <strong>10s - 30s</strong></span>
      <span>Model: <strong>IndicTranscribe + Vakyansh</strong></span>
    </div>
  </header>

  <div class="main-container">
    <div class="sidebar">
      <div class="filters">
        <input type="text" id="searchInput" class="search-box" placeholder="Search Hindi text or filename...">
        <div class="tabs">
          <button class="tab-btn active" data-filter="all">All (100)</button>
          <button class="tab-btn" data-filter="indicvoices">IndicVoices (40)</button>
          <button class="tab-btn" data-filter="gramvaani">GramVaani (20)</button>
          <button class="tab-btn" data-filter="shrutilipi">Shrutilipi (20)</button>
          <button class="tab-btn" data-filter="rasa">Rasa (20)</button>
        </div>
      </div>
      <div class="clip-list" id="clipList"></div>
    </div>

    <div class="content-area">
      <div class="player-card">
        <div class="player-header">
          <div class="clip-title-group">
            <h2 id="curTitle">Select a clip</h2>
            <div class="meta" id="curMeta">---</div>
          </div>
          <div class="nav-buttons">
            <button class="btn" id="prevBtn">&larr; Previous</button>
            <button class="btn" id="nextBtn">Next &rarr;</button>
          </div>
        </div>

        <audio id="audioEl" controls preload="auto"></audio>

        <div class="playback-toolbar">
          <div id="timeDisplay">0:00 / 0:00</div>
          <div class="speed-pills">
            <span>Speed:</span>
            <button class="speed-btn" data-speed="0.75">0.75x</button>
            <button class="speed-btn active" data-speed="1.0">1.0x</button>
            <button class="speed-btn" data-speed="1.25">1.25x</button>
            <button class="speed-btn" data-speed="1.5">1.5x</button>
          </div>
        </div>
      </div>

      <div class="transcript-view">
        <div>
          <div class="section-title" style="margin-bottom: 8px;">Complete Verbatim Transcript (ASR Output)</div>
          <div class="full-text-box" id="fullTranscript">No clip selected.</div>
        </div>

        <div>
          <div class="section-title" style="margin-bottom: 8px;">Forced Word Alignments (Click any word to seek audio)</div>
          <div class="words-container" id="wordsContainer"></div>
        </div>

        <div class="json-tab">
          <details>
            <summary class="section-title" style="cursor: pointer; user-select: none;">Output JSON Details</summary>
            <pre class="json-viewer" id="jsonViewer" style="margin-top: 10px;">{{}}</pre>
          </details>
        </div>
      </div>
    </div>
  </div>

  <script>
    const CLIPS = {clips_json_str};
    let currentIndex = 0;
    let activeFilter = 'all';
    let searchQuery = '';
    let filteredIndices = [];

    const clipListEl = document.getElementById('clipList');
    const searchInput = document.getElementById('searchInput');
    const audioEl = document.getElementById('audioEl');
    const curTitle = document.getElementById('curTitle');
    const curMeta = document.getElementById('curMeta');
    const fullTranscript = document.getElementById('fullTranscript');
    const wordsContainer = document.getElementById('wordsContainer');
    const jsonViewer = document.getElementById('jsonViewer');
    const timeDisplay = document.getElementById('timeDisplay');
    const prevBtn = document.getElementById('prevBtn');
    const nextBtn = document.getElementById('nextBtn');

    function applyFilter() {{
      const query = searchQuery.trim().toLowerCase();
      filteredIndices = [];
      for (let i = 0; i < CLIPS.length; i++) {{
        const c = CLIPS[i];
        const matchDataset = (activeFilter === 'all') || (c.dataset.toLowerCase() === activeFilter);
        const matchSearch = (!query) || c.clip.toLowerCase().includes(query) || c.transcript.toLowerCase().includes(query);
        if (matchDataset && matchSearch) {{
          filteredIndices.push(i);
        }}
      }}
      renderSidebar();
      if (!filteredIndices.includes(currentIndex) && filteredIndices.length > 0) {{
        loadClip(filteredIndices[0]);
      }}
    }}

    function renderSidebar() {{
      clipListEl.innerHTML = '';
      filteredIndices.forEach(idx => {{
        const c = CLIPS[idx];
        const item = document.createElement('div');
        item.className = 'clip-item' + (idx === currentIndex ? ' active' : '');
        item.onclick = () => loadClip(idx);

        const badgeClass = c.style === 'read' ? 'badge-read' : 'badge-extempore';
        item.innerHTML = `
          <div class="clip-item-header">
            <span>${{c.clip}}</span>
            <span class="badge ${{badgeClass}}">${{c.style}}</span>
          </div>
          <div class="clip-item-meta">
            <span>${{c.dataset}}</span>
            <span>&bull;</span>
            <span>${{c.duration}}s</span>
          </div>
          <div class="clip-item-preview">${{c.transcript || '(no transcript)'}}</div>
        `;
        clipListEl.appendChild(item);
      }});
    }}

    function loadClip(index) {{
      currentIndex = index;
      const c = CLIPS[index];
      if (!c) return;

      audioEl.src = c.audio_src;
      curTitle.innerHTML = `
        ${{c.clip}}
        <span class="badge ${{c.style === 'read' ? 'badge-read' : 'badge-extempore'}}">${{c.style}}</span>
      `;
      curMeta.innerHTML = `
        <span><strong>Dataset:</strong> ${{c.dataset}}</span>
        <span>&bull;</span>
        <span><strong>Duration:</strong> ${{c.duration}}s</span>
        <span>&bull;</span>
        <span><strong>Words:</strong> ${{c.words.length}}</span>
      `;

      fullTranscript.textContent = c.transcript || '(no transcript)';
      jsonViewer.textContent = JSON.stringify(c.output_json, null, 2);

      wordsContainer.innerHTML = '';
      c.words.forEach((w, wIdx) => {{
        const chip = document.createElement('div');
        chip.className = 'word-chip';
        chip.dataset.start = w.start;
        chip.dataset.end = w.end;
        chip.onclick = () => {{
          audioEl.currentTime = w.start;
          audioEl.play();
        }};
        chip.innerHTML = `
          <div class="word-text">${{w.w}}</div>
          <div class="word-timing">${{w.start.toFixed(2)}}s - ${{w.end.toFixed(2)}}s</div>
        `;
        wordsContainer.appendChild(chip);
      }});

      renderSidebar();
    }}

    audioEl.addEventListener('timeupdate', () => {{
      const t = audioEl.currentTime;
      const dur = audioEl.duration || 0;
      const formatTime = s => {{
        const m = Math.floor(s / 60);
        const sec = Math.floor(s % 60);
        return `${{m}}:${{sec < 10 ? '0' : ''}}${{sec}}`;
      }};
      timeDisplay.textContent = `${{formatTime(t)}} / ${{formatTime(dur)}}`;

      const chips = wordsContainer.querySelectorAll('.word-chip');
      chips.forEach(chip => {{
        const start = parseFloat(chip.dataset.start);
        const end = parseFloat(chip.dataset.end);
        if (t >= start && t <= end) {{
          chip.classList.add('active');
        }} else {{
          chip.classList.remove('active');
        }}
      }});
    }});

    searchInput.addEventListener('input', (e) => {{
      searchQuery = e.target.value;
      applyFilter();
    }});

    document.querySelectorAll('.tab-btn').forEach(btn => {{
      btn.onclick = () => {{
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.dataset.filter;
        applyFilter();
      }};
    }});

    document.querySelectorAll('.speed-btn').forEach(btn => {{
      btn.onclick = () => {{
        document.querySelectorAll('.speed-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        audioEl.playbackRate = parseFloat(btn.dataset.speed);
      }};
    }});

    prevBtn.onclick = () => {{
      const pos = filteredIndices.indexOf(currentIndex);
      if (pos > 0) {{
        loadClip(filteredIndices[pos - 1]);
        audioEl.play();
      }}
    }};

    nextBtn.onclick = () => {{
      const pos = filteredIndices.indexOf(currentIndex);
      if (pos >= 0 && pos < filteredIndices.length - 1) {{
        loadClip(filteredIndices[pos + 1]);
        audioEl.play();
      }}
    }};

    // Initial load
    applyFilter();
    if (filteredIndices.length > 0) {{
      loadClip(filteredIndices[0]);
    }}
  </script>
</body>
</html>
"""

    player_path = Path("player.html")
    player_path.write_text(html_content, encoding="utf-8")
    print(f"Generated player at: {player_path.resolve()} ({len(html_content)} bytes)")


if __name__ == "__main__":
    main()
