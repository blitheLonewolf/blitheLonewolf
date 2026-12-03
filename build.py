"""
Builds the whole GitHub profile from this one file:

    lonewolf.webp   a ray-traced black hole with the name rising out of it
    README.md       the profile page

Run it:
    pip install numpy pillow
    python build.py

It takes a few minutes. It OVERWRITES README.md in the same folder, so make
text changes in SETTINGS below, not in README.md.
"""
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ───────────────────────── SETTINGS ─────────────────────────
NAME = "LONEWOLF"
SUBTITLE = "DESIGN  ·  PYTHON  ·  DIGITAL EXPERIENCES"
MOTTO = "Building useful things with colour, clarity, and code."
USERNAME = "blitheLonewolf"
EMAIL = "tusharsinghrajput10@gmail.com"
LINKEDIN = "https://linkedin.com/in/tushar-singh-bhadoria-02a69020a"
PORTFOLIO = ""  # add your website address to show a Portfolio link

ABOUT = '''class LoneWolf:
    name = "Tushar"
    role = "Designer & Python enthusiast"
    focus = ["digital experiences", "creative code", "design systems"]
    currently_learning = "Python"
    motto = "Make it useful. Make it clear. Make it memorable."'''

SKILLS = [  # (label, icon name on simpleicons.org)
    ("Python", "python"), ("Figma", "figma"), ("HTML5", "html5"),
    ("CSS", "css"), ("JavaScript", "javascript"), ("Git", "git"),
]

PROJECTS = [  # the Projects section appears once you add at least one line
    # ("Project name", "https://github.com/...", "What it does", "Python"),
]

# ───────────────────────── ANIMATION ────────────────────────
W, H = 1000, 470
SS = 2                       # supersampling, for smooth edges
FPS, SECONDS = 15, 12
HOLE_Y, NAME_Y, SUB_Y = 181, 386, 434
R_IN, R_OUT = 2.6, 11.0      # disk edges, in black hole (Schwarzschild) radii
MAX_HITS = 3                 # times one light ray may cross the disk
OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(3)


def trace_rays():
    """Follow one light ray per pixel backwards from the camera, bent by gravity."""
    w, h = W * SS, H * SS
    distance, tilt = 30.0, np.radians(6)
    camera = np.array([0, distance * np.sin(tilt), -distance * np.cos(tilt)])
    forward = -camera / distance
    right = np.array([1.0, 0, 0])
    up = np.cross(forward, right)
    focal = w / 2 / np.tan(np.radians(52) / 2)

    xs, ys = np.meshgrid(np.arange(w) - w / 2 + .5, np.arange(h) - HOLE_Y * SS + .5)
    rays = forward * focal + right * xs[..., None] - up * ys[..., None]
    vel = (rays / np.linalg.norm(rays, axis=2, keepdims=True)).reshape(-1, 3)
    n = len(vel)
    pos = np.tile(camera, (n, 1))
    h2 = (np.cross(pos, vel) ** 2).sum(1)

    hit_r, hit_phi, hit_shift = (np.zeros((MAX_HITS, n)) for _ in range(3))
    hits = np.zeros(n, int)
    exit_dir = np.zeros((n, 3))
    escaped = np.zeros(n, bool)
    alive = np.arange(n)

    for _ in range(1500):
        p, v = pos[alive], vel[alive]
        dt = np.clip(.06 * (np.linalg.norm(p, axis=1) - .9), .02, 1.5)[:, None]

        def gravity(q):
            return -1.5 * h2[alive, None] * q / np.linalg.norm(q, axis=1, keepdims=True) ** 5

        a = gravity(p)
        p_new = p + v * dt + .5 * a * dt ** 2
        v_new = v + .5 * (a + gravity(p_new)) * dt

        # did the ray pass through the flat disk during this step?
        c = np.where((p[:, 1] * p_new[:, 1] < 0) & (hits[alive] < MAX_HITS))[0]
        if len(c):
            f = p[c, 1] / (p[c, 1] - p_new[c, 1])
            x = p[c] + (p_new[c] - p[c]) * f[:, None]
            r = np.hypot(x[:, 0], x[:, 2])
            inside = (r > R_IN) & (r < R_OUT)
            c, x, r = c[inside], x[inside], r[inside]
            i = alive[c]
            k = hits[i]
            hit_r[k, i] = r
            hit_phi[k, i] = np.arctan2(x[:, 2], x[:, 0])
            beta = np.sqrt(.5 / (r - 1))  # orbital speed of the gas
            motion = np.stack([-x[:, 2], 0 * r, x[:, 0]], 1) / r[:, None]
            direction = v[c] / np.linalg.norm(v[c], axis=1, keepdims=True)
            mu = -(motion * direction).sum(1)
            # Doppler and gravitational shift: why one side is brighter
            hit_shift[k, i] = np.sqrt(1 - 1 / r) * np.sqrt(1 - beta ** 2) / (1 - beta * mu)
            hits[i] += 1

        pos[alive], vel[alive] = p_new, v_new
        radius = np.linalg.norm(p_new, axis=1)
        gone = (radius > 45) & ((p_new * v_new).sum(1) > 0)
        exit_dir[alive[gone]] = v_new[gone]
        escaped[alive[gone]] = True
        alive = alive[~(gone | (radius < 1.02))]  # drop escaped and swallowed rays
        if not len(alive):
            break

    # background stars, seen along each escaped ray's final direction
    sw, sh, stars = 4096, 2048, 3500
    sky = np.zeros((sh, sw, 3), np.float32)
    sx = rng.integers(0, sw, stars)
    sy = (np.arccos(rng.uniform(-1, 1, stars)) / np.pi * (sh - 1)).astype(int)
    tint = np.array([[.78, .85, 1], [1, 1, 1], [1, .92, .8]])[rng.integers(0, 3, stars)]
    sky[sy, sx] = tint * (rng.pareto(2.5, stars) * .18 + .1)[:, None]

    background = np.zeros((n, 3), np.float32)
    e = exit_dir[escaped] / np.linalg.norm(exit_dir[escaped], axis=1, keepdims=True)
    row = (np.arccos(np.clip(e[:, 1], -1, 1)) / np.pi * (sh - 1)).astype(int)
    col = ((np.arctan2(e[:, 0], e[:, 2]) / (2 * np.pi) + .5) * (sw - 1)).astype(int)
    background[escaped] = sky[row, col]
    return hit_r, hit_phi, hit_shift, hits, background


def gas_texture():
    """Layered noise (radius x angle) that wraps around the disk."""
    def noise(nr, na):
        g = rng.random((nr, na))
        img = Image.fromarray((np.hstack([g, g[:, :1]]) * 255).astype(np.uint8))
        return np.asarray(img.resize((1025, 512), Image.BICUBIC), np.float32)[:, :1024] / 255

    tex = .45 * noise(24, 6) + .3 * noise(70, 10) + .25 * noise(180, 24)
    return np.clip((tex - .5) * 1.7 + .58, 0, 1.3)


def make_renderer():
    hit_r, hit_phi, hit_shift, hits, background = trace_rays()
    tex = gas_texture()
    pixels = [np.where(hits > k)[0] for k in range(MAX_HITS)]
    stops = [0, .15, .35, .65, 1.0, 1.6]
    ramp = np.array([[0, 0, 0], [.16, .07, .03], [.55, .30, .14],
                     [.88, .63, .38], [1, .87, .68], [1, .96, .90]])

    def sample(r, angle):
        row = ((r - R_IN) / (R_OUT - R_IN) * 511).astype(int)
        return tex[row, (angle / (2 * np.pi) * 1024).astype(int) % 1024]

    def render(t):
        light = np.zeros((len(background), 3))
        clear = np.ones(len(background))
        for k in range(MAX_HITS):
            i = pixels[k]
            r, phi = hit_r[k, i], hit_phi[k, i]
            spin = 9 * r ** -1.5 * SECONDS * .35
            # two crossfaded copies of the gas make a seamless loop
            s1 = (t / SECONDS) % 1
            s2 = (s1 + .5) % 1
            mix = 1 - abs(2 * s1 - 1)
            gas = (sample(r, phi - spin * (s1 - .5)) * mix
                   + sample(r, phi - spin * (s2 - .5) + 2.1) * (1 - mix))
            edge = np.clip((r - R_IN) / .35, 0, 1) * np.clip((R_OUT - r) / 4, 0, 1)
            glow = gas * edge * (R_IN / r) ** 1.7 * hit_shift[k, i] ** 2.3 * 2.3
            colour = np.stack([np.interp(glow, stops, ramp[:, j]) for j in range(3)], 1)
            colour *= (1 + np.maximum(glow - 1, 0))[:, None]
            opacity = np.clip(edge * (.25 + gas), 0, .95)
            light[i] += colour * (clear[i] * np.clip(opacity * 1.3, 0, 1))[:, None]
            clear[i] *= 1 - opacity

        img = (background * clear[:, None] + light).reshape(H * SS, W * SS, 3)
        base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        bright = Image.fromarray((np.clip(img - .5, 0, 1) * 255).astype(np.uint8))
        out = np.asarray(base.resize((W, H), Image.LANCZOS), np.float32)
        bright = bright.resize((W, H), Image.BILINEAR)
        for radius, strength in ((4, .35), (16, .35), (45, .3)):  # soft bloom
            bloom = np.asarray(bright.filter(ImageFilter.GaussianBlur(radius)), np.float32)
            out = 255 - (255 - out) * (255 - bloom * strength) / 255
        return Image.fromarray(out.astype(np.uint8)).convert("RGBA")

    return render


def load_font(size):
    for path in ("C:/Windows/Fonts/segoeuil.ttf",                 # Windows
                 "/System/Library/Fonts/HelveticaNeue.ttc",       # macOS
                 "/usr/share/fonts/opentype/inter/Inter-Light.otf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def text_layer(text, size, spacing, colour):
    """Letter-spaced text on a transparent layer, drawn at 2x."""
    font = load_font(size * 2)
    widths = [font.getlength(ch) for ch in text]
    total = sum(widths) + spacing * 2 * (len(text) - 1)
    layer = Image.new("RGBA", (int(total) + 40, size * 4))
    draw = ImageDraw.Draw(layer)
    x = 20
    for ch, width in zip(text, widths):
        draw.text((x, size * 2), ch, font=font, anchor="lm", fill=colour)
        x += width + spacing * 2
    return layer


def place(frame, layer, y, scale, blur, alpha):
    if alpha <= .005:
        return
    size = (max(int(layer.width / 2 * scale), 2), max(int(layer.height / 2 * scale), 2))
    img = layer.resize(size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(blur))
    img.putalpha(img.getchannel("A").point(lambda a: int(a * alpha)))
    frame.alpha_composite(img, (int(W / 2 - img.width / 2), int(y - img.height / 2)))


def smooth(x):
    x = min(max(x, 0), 1)
    return x * x * (3 - 2 * x)


def build_animation():
    print("Bending light around the black hole...")
    render = make_renderer()
    title = text_layer(NAME, 52, 28, (247, 242, 235, 255))
    subtitle = text_layer(SUBTITLE, 13, 3, (184, 164, 142, 255))
    frames = []
    total = FPS * SECONDS
    for n in range(total):
        t = n / FPS
        frame = render(t)
        rise = smooth((t - .5) / 3.0)      # name comes out of the hole
        leave = smooth((t - 10.4) / 1.3)   # then fades before the loop restarts
        place(frame, title, HOLE_Y + (NAME_Y - HOLE_Y) * rise, .12 + .88 * rise,
              (1 - rise) * 5 + leave * 5, min(1, rise * 1.6) * (1 - leave))
        place(frame, subtitle, SUB_Y, 1, leave * 4, smooth((t - 3.1) / 1.2) * (1 - leave))
        frames.append(frame.convert("RGB"))
        if (n + 1) % 30 == 0:
            print(f"  frame {n + 1}/{total}")
    frames[0].save(OUT / "lonewolf.webp", save_all=True, append_images=frames[1:],
                   duration=round(1000 / FPS), loop=0, quality=80, method=4)


# ───────────────────────── README ───────────────────────────
def build_readme():
    links = [("Portfolio", PORTFOLIO), ("LinkedIn", LINKEDIN), ("Email", f"mailto:{EMAIL}")]
    link_row = " &nbsp;·&nbsp; ".join(f"[{label}]({url})" for label, url in links if url)
    badges = "\n".join(
        f"![{label}](https://img.shields.io/badge/{quote(label)}-161b22"
        f"?style=for-the-badge&logo={icon}&logoColor=e6c7a0)"
        for label, icon in SKILLS)
    stats = "https://github-readme-stats.vercel.app/api"
    theme = "hide_border=true&bg_color=0d1117&title_color=e6c7a0&text_color=c9d1d9&icon_color=e6c7a0"

    projects = ""
    if PROJECTS:
        rows = "\n".join(f"| **[{n}]({u})** | {d} | {s} |" for n, u, d, s in PROJECTS)
        projects = f"## Projects\n\n| Project | What it does | Built with |\n| :-- | :-- | :-- |\n{rows}\n\n"

    readme = f"""<div align="center">

<img src="./lonewolf.webp" alt="{NAME} emerging from a black hole" width="100%" />

**{MOTTO}**

{link_row}

</div>

## About

```python
{ABOUT}
```

## Toolkit

<div align="center">

{badges}

</div>

{projects}## GitHub activity

<div align="center">

<img height="165" src="{stats}?username={USERNAME}&show_icons=true&{theme}" alt="GitHub stats" />
<img height="165" src="{stats}/top-langs/?username={USERNAME}&layout=compact&{theme}" alt="Top languages" />

<img height="165" src="https://streak-stats.demolab.com/?user={USERNAME}&hide_border=true&background=0D1117&ring=E6C7A0&fire=E6C7A0&currStreakNum=C9D1D9&sideNums=C9D1D9&currStreakLabel=E6C7A0&sideLabels=C9D1D9&dates=8B949E&stroke=0D1117" alt="Contribution streak" />

</div>
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    build_animation()
    build_readme()
    print("Done: README.md and lonewolf.webp are ready to upload.")
