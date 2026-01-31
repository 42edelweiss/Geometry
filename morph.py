import numpy as np
import matplotlib as mpl
import os

# (OPTION) d�finir ffmpeg avant l'animation si tu veux exporter MP4
# mpl.rcParams["animation.ffmpeg_path"] = r"C:\Path\to\ffmpeg.exe"

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# =========================
# (A) PARAMS
# =========================
fps = 60
dpi = 180
outfile = "polyhedra_morph.mp4"
frames_dir = "frames_poly_morph"

# qualit� visuelle: nombre de directions sur la sph�re (plus = plus lisse)
K = 1600  # 800-2500 selon ta machine

# timing (en secondes)
hold_time = 0.6       # pause sur chaque forme
morph_time = 2.4      # dur�e de morph entre deux formes
t_max = 4*hold_time + 3*morph_time  # cube->tetra->octa->icosa

# =========================
# (B) POLYHEDRA DEFINITIONS (vertices + triangular faces)
# =========================
def normalize(V):
    V = np.asarray(V, float)
    r = np.max(np.linalg.norm(V, axis=1))
    return V / r

# ---- Cube ----
V_cube = normalize([
    [-1,-1,-1],[ 1,-1,-1],[ 1, 1,-1],[-1, 1,-1],
    [-1,-1, 1],[ 1,-1, 1],[ 1, 1, 1],[-1, 1, 1]
])
F_cube = [
    [0,1,2],[0,2,3],      # bottom
    [4,6,5],[4,7,6],      # top
    [0,5,1],[0,4,5],      # front
    [2,7,3],[2,6,7],      # back
    [0,3,7],[0,7,4],      # left
    [1,5,6],[1,6,2]       # right
]

# ---- Tetrahedron ---- (4 sommets)
V_tetra = normalize([
    [ 1, 1, 1],
    [ 1,-1,-1],
    [-1, 1,-1],
    [-1,-1, 1]
])
F_tetra = [
    [0,1,2],
    [0,3,1],
    [0,2,3],
    [1,3,2]
]

# ---- Octahedron ---- (6 sommets)
V_octa = normalize([
    [ 1,0,0],[-1,0,0],
    [0, 1,0],[0,-1,0],
    [0,0, 1],[0,0,-1]
])
F_octa = [
    [0,2,4],[2,1,4],[1,3,4],[3,0,4],
    [2,0,5],[1,2,5],[3,1,5],[0,3,5]
]

# ---- Icosahedron ---- (12 sommets, phi)
phi = (1 + 5**0.5)/2
V_icosa = normalize([
    [-1,  phi, 0],[ 1,  phi, 0],[-1, -phi, 0],[ 1, -phi, 0],
    [0, -1,  phi],[0,  1,  phi],[0, -1, -phi],[0,  1, -phi],
    [ phi, 0, -1],[ phi, 0,  1],[-phi, 0, -1],[-phi, 0,  1]
])
F_icosa = [
    [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
    [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
    [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
    [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]
]

# =========================
# (C) Fibonacci sphere directions (same for all shapes)
# =========================
def fibonacci_sphere(n):
    # points approximately uniform on the sphere
    i = np.arange(n)
    golden = (1 + 5**0.5) / 2
    theta = 2*np.pi * i / golden
    z = 1 - 2*(i + 0.5)/n
    r = np.sqrt(np.maximum(0.0, 1 - z*z))
    x = r*np.cos(theta)
    y = r*np.sin(theta)
    U = np.stack([x,y,z], axis=1)
    return U

U = fibonacci_sphere(K)  # (K,3)

# =========================
# (D) Ray intersection with polyhedron via face planes
#     For each face, compute outward normal n and d = n�v0
#     Then for direction u: t = min_{faces with n�u>0} d/(n�u)
# =========================
def face_planes(V, F):
    V = np.asarray(V, float)
    planes = []
    for (a,b,c) in F:
        v0, v1, v2 = V[a], V[b], V[c]
        n = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        d = np.dot(n, v0)

        # ensure origin is inside: we want n�0 <= d (i.e., 0 <= d)
        # if d is negative, flip
        if d < 0:
            n = -n
            d = -d
        planes.append((n, d))
    return planes

def surface_points_from_directions(V, F, U):
    planes = face_planes(V, F)
    Ns = np.stack([p[0] for p in planes], axis=0)  # (m,3)
    Ds = np.array([p[1] for p in planes], float)   # (m,)

    # compute n�u for all faces and directions
    # dots shape: (m,K)
    dots = Ns @ U.T
    # only constraints with dots > 0 apply
    mask = dots > 1e-12
    # ratio d/(n�u)
    ratios = np.full_like(dots, np.inf, dtype=float)
    ratios[mask] = (Ds[:,None] / dots)[mask]
    t = np.min(ratios, axis=0)  # (K,)
    P = U * t[:,None]           # (K,3)
    return P

P_cube  = surface_points_from_directions(V_cube,  F_cube,  U)
P_tetra = surface_points_from_directions(V_tetra, F_tetra, U)
P_octa  = surface_points_from_directions(V_octa,  F_octa,  U)
P_icosa = surface_points_from_directions(V_icosa, F_icosa, U)

shapes = [
    ("Cube", P_cube),
    ("T�tra�dre", P_tetra),
    ("Octa�dre", P_octa),
    ("Icosa�dre", P_icosa),
]

# =========================
# (E) Timeline: hold + morph segments
# =========================
def build_timeline(fps, hold_time, morph_time, n_shapes):
    hold_frames  = int(round(hold_time * fps))
    morph_frames = int(round(morph_time * fps))

    # segments: hold shape0, morph0->1, hold1, morph1->2, hold2, morph2->3, hold3
    segments = []
    for s in range(n_shapes - 1):
        segments.append(("hold", s, s, hold_frames))
        segments.append(("morph", s, s+1, morph_frames))
    segments.append(("hold", n_shapes-1, n_shapes-1, hold_frames))

    # expand into per-frame mapping
    mapping = []
    for kind, a, b, L in segments:
        for k in range(L):
            if kind == "hold":
                mapping.append((a, b, 0.0))
            else:
                alpha = k / max(1, (L-1))
                # smoothstep for nicer morph
                alpha = alpha*alpha*(3 - 2*alpha)
                mapping.append((a, b, alpha))
    return mapping

mapping = build_timeline(fps, hold_time, morph_time, len(shapes))
total_frames = len(mapping)

# =========================
# (F) Figure (cinematic black)
# =========================
fig = plt.figure(figsize=(10.5, 6), facecolor="black")
ax = fig.add_subplot(111, projection="3d")
ax.set_facecolor("black")
ax.tick_params(colors="white", labelsize=8)
for sp in ax.spines.values():
    sp.set_color("white")

lim = 1.35
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
ax.set_box_aspect((1,1,1))
ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

title_text = fig.text(0.02, 0.96, "", color="white", fontsize=12, ha="left", va="top")
sub_text   = fig.text(0.02, 0.92, "", color="white", fontsize=10, ha="left", va="top")

# Artists: point cloud + tracked point + trail
pts = ax.scatter([], [], [], s=6, c=(0.2, 1.0, 1.0, 0.75))
tracked, = ax.plot([], [], [], marker="o", markersize=7, color=(1.0, 0.2, 0.2, 1.0))
trail,   = ax.plot([], [], [], lw=1.6, color=(1.0, 0.2, 0.9, 0.9))

# choose one direction index to track (a "comet")
track_idx = int(0.12 * K)

# =========================
# (G) Animation update
# =========================
def init():
    pts._offsets3d = ([], [], [])
    tracked.set_data([], []); tracked.set_3d_properties([])
    trail.set_data([], []); trail.set_3d_properties([])
    title_text.set_text("")
    sub_text.set_text("")
    return []

def update(frame):
    a, b, alpha = mapping[frame]
    name_a, Pa = shapes[a]
    name_b, Pb = shapes[b]

    P = (1 - alpha)*Pa + alpha*Pb

    # update points
    pts._offsets3d = (P[:,0], P[:,1], P[:,2])

    # comet (trail)
    # accumulate a short trail in time using recent frames
    tail = 90  # frames of trail
    j0 = max(0, frame - tail)
    comet_path = []
    for f in range(j0, frame+1):
        aa, bb, al = mapping[f]
        _, Paa = shapes[aa]
        _, Pbb = shapes[bb]
        Pf = (1 - al)*Paa + al*Pbb
        comet_path.append(Pf[track_idx])
    comet_path = np.array(comet_path)

    tracked.set_data([P[track_idx,0]], [P[track_idx,1]])
    tracked.set_3d_properties([P[track_idx,2]])

    trail.set_data(comet_path[:,0], comet_path[:,1])
    trail.set_3d_properties(comet_path[:,2])

    # titles
    if a == b:
        title_text.set_text(f"{name_a}")
        sub_text.set_text("Hold")
    else:
        title_text.set_text(f"{name_a}  ?  {name_b}")
        sub_text.set_text(f"Morph  ?={alpha:.2f}")

    # cinematic camera
    tt = frame / fps
    ax.view_init(elev=18 + 10*np.sin(0.55*tt), azim=25 + 35*tt)

    return []

anim = FuncAnimation(fig, update, init_func=init,
                     frames=total_frames, interval=1000/fps, blit=False)

plt.show()

# =========================
# (H) EXPORT FRAMES PNG (option)
# =========================
# os.makedirs(frames_dir, exist_ok=True)
# for k in range(total_frames):
#     update(k)
#     fig.savefig(f"{frames_dir}/frame_{k:05d}.png", dpi=dpi)
# print("Frames saved in:", frames_dir)

# =========================
# (I) EXPORT MP4 (option)
# =========================
writer = FFMpegWriter(fps=fps, bitrate=3200)
anim.save(outfile, writer=writer, dpi=dpi)
print("Saved:", outfile)
