# Design Brief — Kinect Mocap Studio

## 1. The product in one breath

| Field | Answer |
|---|---|
| What it is | Native Windows desktop motion capture studio combining Xbox One Kinect v2 Time-of-Flight depth hardware with local RTX CUDA AI (GVHMR, 1080p Hand/Face) for 3D character animation and Blender 5.3 / RAGE retargeting. |
| Who it is for | Solo indie filmmaker and technical animator (Windows 11 x64 desktop, NVIDIA RTX 3060+, daily multi-hour capture/review sessions in a dim room). |
| The job they hire it for | When I perform a scene in front of my Kinect v2, I want to record clean raw frames, solve and inspect floor/limb accuracy at a glance, polish skating or loops in seconds, and ship directly into Blender 5.3 / RAGE without fighting UI clutter. |
| Business goal for this piece of work | Eliminate AI-template visual noise and clipping bugs; make capture, inspection, polish, and export feel like a calm, precision Windows 11 cinema stage instrument. |
| Market & audience locale | International English UI (creator based in Bosnia & Herzegovina / EU) · English (`en`), Latin script · Windows 11 x64 desktop · Metric units (`m`, `cm`), SMPTE timecode (`MM:SS:FF`). |
| Primary language | `en` — creator requested English UI for both personal workflow and public GitHub distribution (`kreativastudio-ba/KinectMocapStudio`). |
| Platform(s) | Native Windows 11 desktop (PySide6 / Qt 6 + OpenGL 3D Viewport + Win32 DWM). |
| Expression register | **R1 Utility** — because this is a daily, repeated professional tool where the 3D Stage Viewport and motion telemetry must own visual attention with zero decorative chrome. |
| Interaction depth | **I3 Demonstrative** — signature interaction: live 3D Stage Viewport + scrubbable SMPTE timeline with foot-contact & audio waveform tracks that directly drive trim range, GPU solve, non-destructive CPU polish, and real-time UDP Live Link to Blender 5.3. |
| Design language | `dark;low;system;tight;soft;product;left;functional;solid` — aligned with native Windows 11 Fluent 2 + broadcast VFX instruments (DaVinci Resolve, Blender 5.3, Vicon Shogun). |
| Mode | **Standard** |
| Surface type | Product UI (Operate — data-dense 3D studio workstation). |
| Scope of this engagement | Full UI redesign (L5 Production) backed by W3C DTCG design tokens (`tokens/*.json`). |

## 2. The memorable thing

> "What is the ONE thing someone should remember after seeing this for the first time?"

It feels like an ARRI camera viewfinder fused with a native Windows 11 Fluent workstation: warm matte tungsten-charcoal surfaces, crisp hairline rules, custom geometric studio icons, and a dominant 3D stage where a single Tally Amber-Vermilion signal guides your eye straight to the active action.

## 3. Constraints (real ones)

- **Existing or preferred design system:** Match Windows 11 Fluent Design (Mica-inspired layered neutrals, native DWM dark caption bar, `Segoe UI Variable` optical type, `4px/8px` radius hierarchy, optional Windows 11 System Accent sync) delivered as a clean W3C DTCG token system (`tokens/*.json` → `build/tokens.flat.json`).
- **Visual assets available:** Real-time 3D OpenGL mannequin/skeleton/point-cloud viewport, live 1080p RGB camera feed, 16-bit ToF depth feed, custom geometric 16px vector icons (no photographs needed — `Anchor type: product-first`).
- **Brand assets that are fixed:** `assets/kinect_mocap.ico` (to be harmonized with the new Tally Console palette if helpful; app identity "Kinect Mocap Studio" by Kreativa Studio).
- **Tech stack:** Python 3.12 + PySide6 (Qt 6.12) + PyOpenGL + Win32 `dwmapi.dll`.
- **Accessibility target:** WCAG 2.2 AA everywhere (body & metadata ≥ 4.5:1, UI borders/icons ≥ 3:1, APCA Lc ≥ 75 primary / ≥ 60 secondary), full keyboard shortcuts (`F9`, `Space`, `←/→`, `I/O`, `1/2/3`, `M`), visible 2px keyboard focus rings, zero color-only status.
- **Localization:** English (`en`), metric units (`m`, `cm`), SMPTE timecode.
- **Performance / device floor:** Smooth 30–60 FPS OpenGL viewport on Windows 11 x64 with RTX 3060 while recording/scrubbing 1080p RGB + depth.
- **Timeline & fidelity expected:** Production-ready PySide6 + OpenGL implementation, verified via screenshots, `contrast.py --tokens`, `build_tokens.py --check`, E2E tests, and v3.1.0 Windows installer release.

## 4. Users

| Proto-persona | Context of use | Top 3 tasks | Top frustration today | What "good" feels like to them |
|---|---|---|---|---|
| Solo RAGE / GTA 6 Cinematic Creator | Dim home studio room, standing 2.5m from Kinect v2, iterating takes for Blender 5.3 / RAGE retargeting | 1. Record solo with countdown + audio<br>2. Solve on GPU & immediately inspect floor/foot skating<br>3. Polish & send cleanly to Blender 5.3 / FBX | Cluttered neon-cyan dark UI, emoji icons, card-in-card noise, truncated labels (`LeftLowe`, `[✓ SOLVI`), tiny viewport under monitors | Stepping back and seeing a calm, dark, hardware-grade stage where every control has a crisp job, zero clipping, and zero distractions |

## 5. Competitive & reference landscape

| Product | What they do well (steal the principle, not the pixels) | Where they fail users | Visual cliché they share |
|---|---|---|---|
| **DaVinci Resolve** (Blackmagic Design) | Dedicated bottom/top workflow mode pages (Cut/Edit/Color/Deliver), warm dark grading-safe neutral grey, viewport dominance | Complex nested menus for solo beginners | Dense 11px micro-text |
| **Blender 5.3** | Unified dark neutral workspace, hairline panel separation, single-click property drawers, zero decorative gradients | Steep discovery curve for mocap capture | Flat undifferentiated grey tabs |
| **Vicon Shogun / OptiTrack Motive** | Dominant 3D capture volume, crisp tabular frame/residual diagnostics, optical floor grid | Enterprise licensing & dated Win32 chrome | Harsh high-saturation bone wires on pitch black |
| **ARRI Alexa 35 Viewfinder / Camera OS** *(non-UI hardware)* | Unmistakable Tally Red strictly for REC, clean matte black-charcoal instrument frame, zero non-essential chrome | N/A (hardware) | N/A |
| **Teenage Engineering TP-7 / Field System** *(non-UI hardware)* | Tactile geometric transport marks, disciplined single warm vermilion accent on matte neutral hardware | N/A (hardware) | N/A |
| **Windows 11 Fluent 2 (Photos / Terminal / Settings)** | Native DWM dark titlebar, layered Mica neutral steps, 3px left selection indicator pill, `Segoe UI Variable` optical sizing | Consumer apps can feel overly spacious for pro VFX | Generic blue-only default accent |

**Category conventions we must respect (table stakes):** Dark stage polarity (preserves night/dim-room vision and 3D depth contrast), dominant central 3D viewport (≥ 65% width), bottom SMPTE timeline transport bar, left take bin, right contextual inspector.
**Category conventions we will deliberately break, and why:** Replace pitch-black + neon-cyan/pink VFX wires and emoji buttons with warm tungsten-charcoal Fluent layers, clay-sculpted 3D mannequin tones, custom 1.5px vector icons, and one disciplined Tally Amber-Vermilion accent.

## 6. Brand attributes → visual consequences

| Attribute | Anti-attribute (what we are NOT) | Visual consequence |
|---|---|---|
| **Instrumented** | *Gamified / neon-AI* | Matte tungsten-charcoal Mica surfaces (`L≈0.18–0.27`), 1px structural hairlines, tabular `Cascadia Mono` telemetry, zero gradients, zero glow shadows, zero emoji icons |
| **Calm** | *Cardocalypse / cluttered* | Separation by whitespace + alignment + 1px hairlines (cards only for selectable Takes), collapsible drawers for advanced tuning, 1-click full-stage Monitor hide |
| **Native** | *Generic web-in-desktop* | Native Windows 11 DWM dark titlebar + border sync, `Segoe UI Variable` optical typography, Fluent 2 `4px/8px` radius hierarchy, 3px left active pill, optional Windows 11 System Accent mode |

## 7. Success criteria

- Design is done when:
  - 100% of UI colors, spacing, radii, and fonts load from compiled W3C DTCG tokens (`tokens/*.json` → `build/tokens.flat.json`), with **0 hardcoded hex literals** in UI component files.
  - `build_tokens.py --check` exits 0 with 0 errors and 0 palette warnings.
  - `contrast.py --tokens build/tokens.flat.json` and `contrast.py --pairs design/contrast-pairs.txt` exit 0 (100% WCAG 2.2 AA pass in both Dark and Light modes).
  - Real captured screenshots of **Capture**, **Review**, **Export**, and **Light Mode** show zero text clipping, zero `&` mnemonic bugs, zero emoji icons, live RGB/Depth monitor frames visible, and pass the Studio Test at Grade A/B.
- All 6 end-to-end tests + headless Blender 5.3.1 verification pass cleanly.

## 8. Open questions & assumptions

| # | Question | Assumption if unanswered | Risk if wrong | Owner |
|---|---|---|---|---|
| 1 | Light mode frequency | Dark studio mode is the default; Light mode (Daylight Drafting) is provided as a complete DTCG token mode switchable from `View → Theme` | Low — user can toggle in 1 click | Studio |
| 2 | Tally Amber vs Windows 11 System Accent | Default accent is Cinema Tally Amber-Vermilion (`H=38°`, matches ARRI/TE posture); `View → Accent` also offers live Windows 11 System Accent sync | Low — both share identical semantic tokens and contrast guards | Studio |
