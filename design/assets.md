# Assets — Kinect Mocap Studio

## Art direction (from `design/DESIGN.md`)

| Dimension | Decision |
|---|---|
| Anchor type | `product-first` (live 3D OpenGL Stage Viewport + RGB/ToF Depth sensor feeds) |
| Subject | Articulated 52-bone humanoid clay mannequin, RGB-D point cloud, calibrated metric floor stage |
| Light | Neutral studio directional key light from upper-front-left + cool subtle rim fill |
| Treatment | Matte tungsten-charcoal stage well (`surface.sunken`), clay graphite torso, subtle slate-sage left / warm bronze right limb coding |
| Photographs needed | None — native desktop hardware capture & 3D animation instrument |
| Banned | Neon cyan/hot-pink toy wires, emoji icons, gradient hero buttons, stock imagery |

## Vector Icons

| Item | Style / system | Source | Licence | Notes |
|---|---|---|---|---|
| Studio icon family | Custom 16×16 geometric vector icons (`1.5px` stroke, `RoundCap`/`RoundJoin`) | `app/ui/icons.py` (QPainter vector paths) | Project MIT / Kreativa Studio | Dynamically colored from semantic tokens (`text.primary`, `text.secondary`, `text.on-action`, `status.*`); zero emoji anywhere |

## Typefaces

| Role | Family | Weights | Source | Licence | Self-hosted? |
|---|---|---|---|---|---|
| Display / Headers | `Segoe UI Variable Display` (fallback `Segoe UI`) | 600 | Native Windows 11 OS | Microsoft Windows OS | OS-native |
| UI / Body | `Segoe UI Variable Text` (fallback `Segoe UI`) | 400, 600 | Native Windows 11 OS | Microsoft Windows OS | OS-native |
| Telemetry / SMPTE | `Cascadia Mono` (fallback `Consolas`) | 400, 600 | Native Windows 11 OS | SIL OFL 1.1 / OS | OS-native |

## Brand Marks

| Asset | Format | Where it lives | Notes |
|---|---|---|---|
| App & Installer Icon | Multi-size `.ico` (16–256px) + `.png` | `assets/kinect_mocap.ico`, `assets/kinect_mocap.png` | Re-styled to match Tally Console tungsten-charcoal + Tally Amber-Vermilion palette |
