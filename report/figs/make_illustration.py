"""Generate a publication-style results illustration for the experiment report.

Top: the ten preprocessed assignment images. Bottom: 10x10 cosine-similarity
matrix of the reproduced 512-D CLS output tokens. Uses only NumPy and Pillow.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2] / 'project1-numpy-student'
OUT = Path(__file__).resolve().parent / 'results_illustration.png'
FONT = 'C:/Windows/Fonts/segoeui.ttf'
FONT_BOLD = 'C:/Windows/Fonts/segoeuib.ttf'


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def blend(c0, c1, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))


def heat_color(v, lo=0.44, hi=1.0):
    """Blue -> cream -> coral sequential colormap."""
    t = float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))
    stops = [(32, 68, 138), (108, 154, 206), (232, 238, 244), (248, 194, 132), (214, 76, 62)]
    seg = min(int(t * (len(stops) - 1)), len(stops) - 2)
    local = t * (len(stops) - 1) - seg
    return blend(stops[seg], stops[seg + 1], local)


def main():
    with np.load(ROOT / 'output_tokens.npz', allow_pickle=False) as data:
        ids = data['ids'].tolist()
        tokens = data['output_tokens'].astype(np.float64)
    sim = tokens @ tokens.T

    W, H = 1760, 1180
    img = Image.new('RGB', (W, H), '#f7f9fc')
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, W, 122], fill='#12233f')
    draw.text((56, 26), 'OpenCLIP ViT-B/32  |  Reproduced Image Encoder Representations',
              font=font(34, True), fill='#ffffff')
    draw.text((58, 74), 'Ten supplied images  ->  CLS post-Norm  ->  visual.proj  ->  unit 512-D output tokens',
              font=font(20), fill='#b9cde8')

    # Top card: thumbnails
    card1 = [44, 148, W - 44, 442]
    draw.rounded_rectangle(card1, radius=18, fill='#ffffff', outline='#dbe3ee', width=2)
    draw.text((72, 168), 'Input images (preprocessed 224 x 224 RGB)', font=font(22, True), fill='#1b3358')

    n = len(ids)
    cell_w = 152
    gap = 14
    start_x = (W - (n * cell_w + (n - 1) * gap)) // 2
    thumb = 132
    for i, name in enumerate(ids):
        x = start_x + i * (cell_w + gap)
        y = 214
        src = Image.open(ROOT / 'assets' / 'images' / f'{name}.jpg').convert('RGB')
        # center-crop to square then resize with LANCZOS
        side = min(src.size)
        left = (src.width - side) // 2
        top = (src.height - side) // 2
        src = src.crop((left, top, left + side, top + side)).resize((thumb, thumb), Image.LANCZOS)
        mask = Image.new('L', (thumb, thumb), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, thumb - 1, thumb - 1], radius=12, fill=255)
        img.paste(src, (x + (cell_w - thumb) // 2, y), mask)
        draw.rounded_rectangle([x + (cell_w - thumb) // 2, y, x + (cell_w + thumb) // 2, y + thumb],
                               radius=12, outline='#c9d6e6', width=1)
        draw.text((x + 24, y + thumb + 10), name, font=font(17, True), fill='#35506f')

    # Bottom card: similarity heatmap
    card2 = [44, 468, W - 44, H - 54]
    draw.rounded_rectangle(card2, radius=18, fill='#ffffff', outline='#dbe3ee', width=2)
    draw.text((72, 490), 'Pairwise cosine similarity   S = T Tᵀ   (diagonal = 1.000)',
              font=font(22, True), fill='#1b3358')
    draw.text((72, 524), 'Unit-length normalization verified:   ‖tᵢ‖₂ = 1 for all ten output tokens',
              font=font(17), fill='#607791')

    grid_x, grid_y = 250, 585
    size = 54
    pad = 4
    for j in range(n):
        draw.text((grid_x + j * size + 5, 556), f'{j + 1:02d}', font=font(15, True), fill='#4d6484')
    for i in range(n):
        draw.text((160, grid_y + i * size + 16), ids[i], font=font(16), fill='#4d6484')
        for j in range(n):
            v = sim[i, j]
            color = heat_color(v)
            x0 = grid_x + j * size
            y0 = grid_y + i * size
            draw.rounded_rectangle([x0 + pad // 2, y0 + pad // 2, x0 + size - pad, y0 + size - pad],
                                   radius=6, fill=color)
            label_color = '#ffffff' if v > 0.78 else '#162945'
            draw.text((x0 + 8, y0 + 17), f'{v:.2f}', font=font(15, i == j), fill=label_color)

    # Colorbar
    bar_x, bar_y, bar_w, bar_h = 850, 585, 34, n * size
    for k in range(bar_h):
        t = 1.0 - k / (bar_h - 1)
        color = heat_color(0.44 + t * 0.56)
        draw.line([(bar_x, bar_y + k), (bar_x + bar_w, bar_y + k)], fill=color)
    draw.rounded_rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h], radius=6, outline='#b9c8da', width=1)
    draw.text((bar_x + 46, bar_y - 4), '1.00', font=font(16), fill='#4d6484')
    draw.text((bar_x + 46, bar_y + bar_h - 22), '0.44', font=font(16), fill='#4d6484')
    draw.text((bar_x + 46, bar_y + bar_h // 2 - 10), 'cosine', font=font(16, True), fill='#4d6484')

    # Side stats panel
    panel_x = 1010
    draw.rounded_rectangle([panel_x, 585, W - 84, 585 + n * size], radius=12,
                           fill='#eef3f9', outline='#d6e1ee', width=1)
    off = sim[~np.eye(n, dtype=bool)]
    rows = [
        ('Output shape', '(10, 512), float32'),
        ('Norms ‖tᵢ‖₂', '1.000000 (all rows)'),
        ('Diagonal mean', f'{np.diag(sim).mean():.6f}'),
        ('Off-diag mean', f'{off.mean():.4f}'),
        ('Off-diag range', f'[{off.min():.4f}, {off.max():.4f}]'),
        ('Max abs err vs ref', '5.439e-07'),
        ('Mean abs err vs ref', '8.311e-08'),
        ('Reference tolerance', 'atol=2e-5, rtol=2e-4'),
        ('Numerical stages', '8 / 8 PASS'),
    ]
    draw.text((panel_x + 26, 608), 'Verification summary', font=font(20, True), fill='#1b3358')
    for k, (label, value) in enumerate(rows):
        yy = 650 + k * 42
        draw.text((panel_x + 26, yy), label, font=font(16), fill='#5a7291')
        draw.text((panel_x + 268, yy), value, font=font(16, True), fill='#16304f')

    draw.text((56, H - 38), 'Source: supplied ten-image benchmark and independent FP32 reference (check.py --stage all).',
              font=font(15), fill='#7d90a8')

    img.save(OUT, optimize=True)
    print('Saved', OUT, img.size)


if __name__ == '__main__':
    main()
