# Geometry Processing & Rendering System

Two graphics systems written in Python: an interactive **mesh simplification** tool built on a half-edge data structure, and a **GPU-accelerated ray tracer** built with Taichi.

<p>
  <img src="gpu-ray-tracer/out/MirrorBalls.png" width="32%" alt="Mirror reflections">
  <img src="gpu-ray-tracer/out/RefractTest.png" width="32%" alt="Refraction">
  <img src="gpu-ray-tracer/out/DOFTest.png" width="32%" alt="Depth of field">
  <img src="gpu-ray-tracer/out/TextureMeshMotion.png" width="32%" alt="Textured mesh with motion blur">
  <img src="gpu-ray-tracer/out/BumpTest.png" width="32%" alt="Bump mapping">
  <img src="gpu-ray-tracer/out/MetaballTest.png" width="32%" alt="Metaballs">
</p>

---

## 1. Mesh Simplification (`mesh-simplification/`)

An interactive viewer that simplifies triangle meshes while preserving their overall shape, for real-time level-of-detail (LOD) rendering.

**Features**
- Half-edge mesh data structure built from OBJ files, with traversal (next / twin) and topology-aware edge collapse
- Quadric-error-metric (QEM) simplification that always collapses the lowest-cost edge, using a priority queue
- Continuous LOD slider with undo/redo of every collapse
- Debug overlays for vertex IDs, face IDs, and the current half-edge
- Sample meshes range from a 4-face tetrahedron to a 144K-face Stanford Bunny (`data/bunny-BIG.obj`)

**Tech:** Python, OpenGL (ModernGL), GLSL, PyQt5, NumPy, trimesh

**Run**
```bash
cd mesh-simplification
python app.py
```

| Key | Action |
|---|---|
| `N` / `T` | Move to next / twin half-edge |
| `C` / `B` | Collapse current / lowest-cost edge |
| `A` | Collapse all edges in cost order |
| `[` / `]` | Decrease / increase level of detail |
| `W` | Toggle wireframe |

---

## 2. GPU Ray Tracer (`gpu-ray-tracer/`)

A ray tracer that renders scenes described in JSON, running in parallel on CPU or GPU through Taichi (CUDA, Metal, or Vulkan).

**Features**
- Hierarchical scene graphs with nested transforms and instancing
- Spheres, planes, boxes, quadrics, triangle meshes, and metaballs
- Shadows, recursive mirror reflection, and refraction
- Texture mapping, bump mapping, and environment maps
- Depth of field, motion blur, area lights, and multi-sample anti-aliasing

**Tech:** Python, Taichi, NumPy, trimesh, JSON5

**Run**
```bash
cd gpu-ray-tracer
python main.py -i scenes/MirrorBalls.json -ti metal   # or cuda / vulkan / cpu
```
Rendered images are written to `out/`. All 28 example scenes are in `scenes/`.

---

*Developed as part of graduate coursework in computer graphics at McGill University, starting from a provided application framework.*
