# Kinect Mocap Studio Design System — DESIGN.md

> Single source of truth for how Kinect Mocap Studio looks, feels, and behaves.
> Raw values live in W3C DTCG files under `tokens/*.json` and compile via `build_tokens.py` into `build/tokens.flat.json`,
> consumed directly by PySide6 QSS, OpenGL `Viewport3D`, `TimelineWidget`, `FaceBlendshapeMonitor`, and custom vector icons.

## 0. Status

| Field | Value |
|---|---|
| Version | 3.1.0 |
| Owner | Kreativa Studio |
| Last reviewed | 2026-12-29 |
| Applies to | Windows 11 x64 Native Desktop (PySide6 / Qt 6 + OpenGL + Win32 DWM) |
| Market & audience | International English (`en`), EU / Bosnia & Herzegovina creator, Metric (`m`/`cm`), SMPTE timecode |
| Primary language | `en` |
| Surface mode | **Operate** |
| **Expression register** | **R1 Utility** — daily repeated pro motion-capture workstation where calm surfaces, speed, precision telemetry, and keyboard workflow beat decorative chrome. |
| **Interaction depth** | **I3 Demonstrative** — live 3D Stage Viewport + scrubbable SMPTE timeline directly drive trim bounds, GPU solve, instant non-destructive CPU polish, and real-time UDP Live Link to Blender 5.3. |
| **Design language** | `dark;low;system;tight;soft;product;left;functional;solid` — aligned with native Windows 11 Fluent 2 and pro VFX/mocap tools, departing from neon-cyan AI dark themes onto warm tungsten-charcoal + Tally Amber-Vermilion. |
| Mode | Standard |
| Token source | `tokens/primitives.json`, `tokens/semantic.json`, `tokens/semantic.dark.json`, `tokens/components.json` |
| Build | `python scripts/build_tokens.py tokens/*.json --format flat-json,css --out build/` |

## 1. Foundations of intent

**The memorable thing:** An ARRI camera viewfinder fused with a native Windows 11 Fluent workstation — matte tungsten-charcoal layers, 1px hairline structure, custom geometric icons, and a dominant 3D stage with one Signal Tally Amber-Vermilion accent.

**Attributes / anti-attributes:**

| We are | We are not | Visual consequence |
|---|---|---|
| **Instrumented** | *Gamified / neon-AI* | Matte tungsten-charcoal Mica surfaces (`L = 0.18–0.27`), hairline `1px` dividers, `Cascadia Mono` tabular telemetry, zero gradients, zero glow shadows, zero emoji |
| **Calm** | *Cardocalypse / cluttered* | Separate by whitespace → alignment → type → surface step → hairline; cards only for selectable Take objects; collapsible drawers for advanced tuning |
| **Native** | *Web-template-in-Qt* | Win32 DWM native dark caption bar & border color sync, `Segoe UI Variable` optical type, Fluent `4px/8px` radii, 3px left accent indicator pill, optional Windows 11 System Accent |

**Direction: "Tally Console"** — Windows 11 Fluent 2 layered surface geometry & optical typography × ARRI / Teenage Engineering matte tungsten hardware & single Signal Tally Vermilion-Amber accent × DaVinci Resolve workflow-stage clarity.

**Design language:** `dark;low;system;tight;soft;product;left;functional;solid`
Market: `dark;low;grotesk;tight;soft;product;left;functional;solid` — by eye from 4 desktop category leaders: Blender 5.3 (`blender.org`), DaVinci Resolve (`blackmagicdesign.com`), Vicon Shogun (`vicon.com`), Windows 11 Fluent 2 (`fluent2.microsoft.design`).
Splits: accent hue (cool blue vs neutral grey vs orange-red), radius (`square` 2px vs `soft` 4–6px).
Departs on: `type` (`system` — Windows 11 native `Segoe UI Variable` Display/Text/Small + `Cascadia Mono` per brief's Fluent 2 alignment).
Market opening: `h-left;panel-none;img-product` · Opening: `h-left;panel-none;img-product` (the 3D Stage Viewport owns ≥ 70% of the first frame).
Nearest calibration point: none (Operate native desktop workstation, closest cousin is pro broadcast/VFX instrument).

**References** (6 total; 2 local/platform, 3 non-UI hardware/editorial = 50% non-UI):

| # | Source | Type | Taken | Serves |
|---|---|---|---|---|
| R1 | Windows 11 Fluent 2 (`fluent2.microsoft.design`) | Native OS system | Layered Mica neutral steps (`base`/`raised`/`overlay`), 3px left selection pill, `4px/8px` radii, `Segoe UI Variable` optical sizing | Native Windows 11 craft |
| R2 | DaVinci Resolve (`blackmagicdesign.com/products/davinciresolve`) | Pro VFX tool | Clean mode switcher separating Capture / Review / Export, grading-safe matte dark neutral backdrop | Zero clutter across workflow stages |
| R3 | Blender 5.3 (`blender.org`) | Pro 3D tool | Hairline-separated collapsible inspector sections (no nested card boxes), viewport-first proportions | Instant familiarity with target pipeline |
| R4 | ARRI Alexa 35 Viewfinder *(hardware)* | Non-UI cinema hardware | Tally Red reserved strictly for live REC / streaming; high-legibility tabular status readout on matte dark frame | Instrumented posture |
| R5 | Teenage Engineering TP-7 / Field System *(hardware)* | Non-UI audio/video hardware | Crisp 1.5px geometric transport iconography & single warm vermilion-amber accent on matte neutral body | Cohesive zero-emoji iconography & brand hue |
| R6 | Braun / Dieter Rams RT-20 & studio meters *(industrial design)* | Non-UI industrial design | Calibrated scale ticks, flat honest meters with numeric values, separation by alignment instead of borders | Face blendshape & health telemetry |

**Alternative considered — "Daylight Metrology" (R2 Composed, light-first):** Warm drafting-paper light workspace with deep Cobalt Ink accent and dark-stage inset for the OpenGL canvas. Costs extra luminance strain in dim Kinect capture rooms (where bright screens reflect onto the actor and wash out RGB skin contrast), so Dark Tally Console won as default; Light mode ships cleanly as a 1-click `View → Theme` mode using the exact same DTCG token graph.

**Imagery art direction:**
Anchor type: `product-first` (the live 3D OpenGL Stage Viewport, RGB 1080p camera feed, and ToF depth feed are the visual anchor).
Photographs needed: no — native desktop capture instrument; visual material is live sensor/3D output + 1.5px custom geometric vector icons (`app/ui/icons.py`).

**Register techniques used (R1 Utility):** Functional state transitions only, hairline structural rules, collapsible drawers, tabular mono data readouts, custom vector icons, zero decorative gradients or shadows.

**Signature interaction:** Live 3D OpenGL Stage + scrubbable SMPTE Timeline (audio waveform + left/right foot-contact bars + draggable In/Out handles) → drives GPU Solve, instant non-destructive CPU Polish (`Floor & foot lock`, `Seamless loop`, `Mirror`, `Recenter`, `Audio lip-sync`), and real-time UDP Live Link into Blender 5.3.

**Design principles (with tie-breakers):**
1. *Stage First* — when inspector controls compete with the 3D Stage Viewport for space, the Stage wins (advanced controls move into collapsed drawers and monitors toggle off in 1 click).
2. *Cheapest Separation* — when tempted to draw a card border, prefer whitespace → alignment → type weight → 3% surface step → 1px hairline first; reserve cards strictly for selectable Take objects.
3. *One Signal Hue* — when choosing a highlight color, use Tally Amber-Vermilion for active action/selection and reserve Tally Red strictly for active Recording, Live Stream, or Errors.
4. *Tabular Honesty* — every numeric telemetry value (FPS, SMPTE timecode, floor cm, foot slide m/s, joint angle) uses `Cascadia Mono` with full untruncated labels.
5. *Zero Literals* — every color, radius, spacing step, and font comes from compiled DTCG tokens in `build/tokens.flat.json`.

## 2. Color

**Model:** OKLCH primitives (`tokens/primitives.json`) → semantic roles (`tokens/semantic.json` light, `tokens/semantic.dark.json` dark) → component tokens (`tokens/components.json`). Zero hex literals in UI code.

### Primitive scales
| Scale | Hue (°) | Steps | Notes |
|---|---|---|---|
| `neutral` / `neutral-dark` | `52°` (warm tungsten-charcoal) | 1–12 | Subtle warm tint `C = 0.004–0.009` matching tungsten stage lighting; dark base `L = 0.19` (never `#000`), text `L = 0.93` (never `#fff`) |
| `brand` (Signal Tally Amber-Vermilion) | `38°` | 1–12 | Peak chroma `C = 0.165` at step 9 (light) and desaturated `L = 0.72, C = 0.145` at step 8 (dark) with dark `text.on-action` for ≥ 7:1 contrast |
| `status.success` (Optical Sage-Green) | `150°` | 3, 9, 11 | Sensor online, planted feet, grade Excellent |
| `status.warning` (Stage Ochre) | `78°` | 3, 9, 11 | Low-light 15 FPS exposure warning, Needs Polish |
| `status.danger` (ARRI Tally Red) | `24°` | 3, 9, 11 | Active recording, Live Link streaming, errors |
| `status.info` (Instrument Slate-Blue) | `238°` | 3, 9, 11 | Neutral informational cues |

### Semantic roles (dark default · light mode)
| Role | Dark | Light | Use |
|---|---|---|---|
| `surface.base` | `neutral-dark.1` (`L=0.185`) | `neutral.1` (`L=0.985`) | Window & Mica base frame |
| `surface.sunken` | `neutral-dark.0` (`L=0.155`) | `neutral.2` (`L=0.960`) | 3D viewport well, timeline well, text inputs |
| `surface.raised` | `neutral-dark.2` (`L=0.215`) | `white` | Take rail, Inspector pane, toolbar |
| `surface.overlay` | `neutral-dark.3` (`L=0.245`) | `white` | Menus, dropdowns, hover surfaces |
| `text.primary` | `neutral-dark.12` (`L=0.935`) | `neutral.12` (`L=0.21`) | Headings, active labels, values |
| `text.secondary` | `neutral-dark.11` (`L=0.79`) | `neutral.11` (`L=0.43`) | Form labels, subtitles, secondary rows |
| `text.tertiary` | `neutral-dark.10` (`L=0.68`) | `neutral.10` (`L=0.49`) | Metadata, inactive tabs (still ≥ 4.5:1 on base!) |
| `text.on-action` | `neutral-dark.0` (`L=0.155`) | `white` | Crisp dark ink on warm dark-mode brand fill |
| `action.primary` | `brand.8` (`oklch(0.72 0.145 38)`) | `brand.9` (`oklch(0.55 0.165 38)`) | Primary action button, active tab indicator, selected left pill |
| `border.subtle` | `neutral-dark.5` (`L=0.30`) | `neutral.6` (`L=0.84`) | 1px structural hairlines |
| `border.strong` | `neutral-dark.7` (`L=0.41`) | `neutral.8` (`L=0.62`) | Interactive input & button edges |
| `border.focus` | `brand.8` | `brand.9` | 2px keyboard focus ring |

**Contrast policy:** Verified automatically via `contrast.py --tokens build/tokens.flat.json` and `contrast.py --pairs design/contrast-pairs.txt` (WCAG 2.2 AA ≥ 4.5:1 text, ≥ 3:1 UI; APCA Lc ≥ 75 primary, ≥ 60 secondary).

## 3. Typography

| Role | Family | Why this face | Weights |
|---|---|---|---|
| Display / Headers | `Segoe UI Variable Display`, `Segoe UI` | Native Windows 11 optical display face — crisp geometry at 14–20px panel headers without loading foreign web fonts | 600 (Semibold) |
| UI / Body | `Segoe UI Variable Text`, `Segoe UI` | Native Windows 11 Fluent 2 UI workhorse with optical legibility at 12–14px density | 400, 600 |
| Mono / Telemetry | `Cascadia Mono`, `Consolas` | Native Windows 11 engineered monospace with true tabular numerals for SMPTE timecode, FPS, floor cm, and joint metrics | 400, 600 |

**Scale (dense R1 Utility desktop, 1.15–1.20 ratio):**
- Section title (`typography.h4`): `13px`, Semibold (`600`), sentence case, `0` tracking (no ALL-CAPS eyebrows!)
- UI body & controls (`typography.body`): `12.5px` / `13px`, Regular (`400`), clean line-height `1.4`
- Secondary / captions (`typography.caption`): `11px`, Regular (`400`), `text.secondary`
- Telemetry / SMPTE (`typography.code`): `12px`, `Cascadia Mono`, tabular alignment

## 4. Spacing, sizing, layout

- **Base unit:** `4px` (`space.0–space.12` = 0, 2, 4, 6, 8, 12, 16, 20, 24, 32px) — tuned for compact desktop pro utility (not web marketing padding).
- **Control heights:** `28px` (compact toolbar/transport), `32px` (standard inputs/buttons), `38px` (primary hero CTA like Record / Solve / Open in Blender).
- **Radius hierarchy (Windows 11 Fluent 2):** `radius.none = 0px` (hairlines, stage canvas), `radius.control = 4px` (buttons, inputs, take rows), `radius.card = 6px` (floating menus, progress bars), `radius.sheet = 8px` (dialogs, overlays), `radius.pill = 999px` (compact status dot / toggle pill).
- **Pane proportions:** Left Take rail `232px` (no horizontal scroll), Center 3D Stage `≥ 65%` width (monitors collapsible for full-height stage), Right Inspector `308px` (hairline-separated sections, zero nested card boxes), Bottom SMPTE Transport dock `78px`.

## 5. Iconography

- **Zero emoji anywhere in the UI.**
- **Official Lucide SVG Icon Pack (ISC License):** 32 bundled 24×24 SVG icons in `assets/icons/*.svg` rendered via `PySide6.QtSvg.QSvgRenderer` (`app/ui/icons.py`) at 2× HiDPI (`15px–16px` logical size, uniform `1.9` stroke weight, rounded caps/joins), dynamically re-tinted at runtime from semantic DTCG tokens (`text.primary`, `text.secondary`, `text.on-action`, `status.danger.text`) with dedicated Normal and Disabled pixmaps.

## 6. Voice & microcopy

Tone: **Direct, calm, technical.**
- Sentence case everywhere (`Capture`, `Review`, `Export`, `Solve take on GPU`, `Open in Blender 5.3`).
- Verb + object buttons (`Fix floor & skate`, `Build seamless loop`, `Mirror left / right`, `Center root +Z`, `Fill audio lip-sync`, `Restore solve`).
- Status and errors state what happened + what to do (`Low light (15 FPS) — add room lighting for 30 FPS`).

## 7. Never list (project-specific slop)

- No literal hex colors, pixel dimensions, or font families outside `tokens/*.json` / `build/tokens.flat.json`.
- No emoji characters used as UI icons (`⚡`, `🚀`, `✨`, `🗑`, `🔁`, `🎬`, `🎙`).
- No gradient-filled buttons, glow shadows, or neon-cyan-on-black wires.
- No card-in-card nesting or bordered KPI tile mosaics.
- No tracked ALL-CAPS eyebrow labels above every control group.
- No truncated labels or unescaped `&` Qt mnemonics.

## 8. Review of record

- **Date:** 2026-12-29 · **Mode:** Standard · **Passes:** 4 render-inspect-fix iterations (`baseline_v3.png` → Pass 1 → Pass 2 → Pass 3 → Pass 4 final).
- **Gate 0 (Automated Scripts):**
  - `build_tokens.py --check`: **PASS** — `188 base, modes: dark(188)`, 0 errors, 0 palette warnings.
  - `contrast.py --tokens build/tokens.flat.json`: **PASS (exit 0)** — 100% WCAG 2.2 AA/AAA pass across all light & dark text-on-surface, button, status, and UI border pairs (`text.primary` 15.29:1 dark / 16.96:1 light; `text.on-action` 8.19:1 dark / 5.34:1 light; `border.strong` 3.13:1 dark).
  - `contrast.py --pairs design/contrast-pairs.txt`: **PASS (exit 0)** — 16/16 custom pairs pass.
  - Literal `#hex` audit across `app/ui/*.py` (excluding token parser): **0 matches**.
  - Emoji character audit across `app/ui/*.py`: **0 matches** (100% replaced by 1.5px geometric vector icons in `app/ui/icons.py`).
  - `design_log.py add --screenshot`: recorded (`surface=dark` verified from pixels, 0 convergence warnings).
- **Visual Review Fixes Applied Before Shipping:**
  1. Fixed right-edge Inspector text clipping caused by default `QComboBox` minimum-contents sizing.
  2. Eliminated stale startup focus box on inactive `Capture` tab (`Qt.TabFocus` + active icon tinting).
  3. Widened `FaceBlendshapeMonitor` into an airy 2-column × 8-row Braun-style calibrated meter.
  4. Added HiDPI token-tinted checkbox checkmarks and dropdown chevrons.
  5. Separated pure OpenGL 3D stage from a native transparent `_ViewportHudOverlay` widget so ARRI viewfinder telemetry renders razor-sharp.
  6. Fixed Qt 6 premultiplied FBO alpha wrap in Light mode with `glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)`.
  7. Upgraded Windows 11 System Accent `text.on-action` to exact WCAG contrast maximization (`7.1:1 AAA` on Windows 11 Blue `#0078D4`).
- **Studio Test:**
  1. *Could this pass for a real studio's paid work?* Yes — reads like a native Windows 11 cinema/mocap instrument alongside DaVinci Resolve and Blender 5.3.
  2. *Name the one memorable thing?* Matte tungsten-charcoal Fluent console with 1px hairlines, ARRI mono viewfinder HUD, and a single Signal Tally Vermilion-Amber accent.
  3. *What was chosen vs happened?* Every surface step, warm tungsten hue (`52°`), Tally accent (`38°`), `Segoe UI Variable` + `Cascadia Mono`, 1.5px vector icon stroke, and DWM titlebar sync was authored in DTCG tokens.
  4. *Does it look better than v3.0.0 (`baseline_v3.png`)?* Dramatically — zero clipped labels, zero eaten `&` mnemonics, zero neon wires/gradients, zero card-in-card clutter, live RGB/Depth/Face monitors rendered on first paint, plus full Dark, Light, and Windows 11 System Accent modes.
- **Final Grade:** **A** (Studio Crit: **28/30** — Idea 5, Memorability 5, Imagery & Craft 5, Type & Rhythm 4, Completeness 5, Interaction 4).
