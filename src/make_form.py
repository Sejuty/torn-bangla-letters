"""Phase 5: printable A4 collection form (50 boxes, one per letter).

  python src/make_form.py --out real/form.pdf

Each box is 28x28 mm with a cut line around it. The target letter and its number are printed ABOVE the
box (outside the cut), so no printed ink ends up on the torn pieces. A tiny light-grey class number
sits in the box corner so a cut-out box can still be identified; it is light enough for real_prep.py's
ink threshold to ignore. Check that on the first test photo.
"""
import argparse
from PIL import Image, ImageDraw, ImageFont

LETTERS = list('অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ') + ['ড়', 'ঢ়', 'য়', 'ৎ', 'ং', 'ঃ', '◌ঁ']
DPI = 300
mm = lambda v: int(round(v / 25.4 * DPI))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='real/form.pdf')
    p.add_argument('--font', default='/System/Library/Fonts/KohinoorBangla.ttc')
    a = p.parse_args()
    W, H = mm(210), mm(297)
    page = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(page)
    big = ImageFont.truetype(a.font, mm(4.2))
    small = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', mm(2.6))
    tiny = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', mm(2.0))
    d.text((mm(10), mm(8)), 'Torn Bangla letters: collection form', font=small, fill='black')
    d.text((mm(10), mm(12.5)), 'Writer ID: ________   Age bracket: ________   Gender: ________   Date: ________   (no names)',
           font=small, fill='black')
    d.text((mm(10), mm(17)), 'Write the letter shown above each box, large, inside the box, with a black pen. Then cut along the dashed lines.',
           font=tiny, fill='black')
    cols, box, gap_x, label_h = 7, 28, 0.5, 5.5
    x0, y0 = (210 - cols * box - (cols - 1) * gap_x) / 2, 20
    for i, letter in enumerate(LETTERS):
        r, c = divmod(i, cols)
        bx, by = x0 + c * (box + gap_x), y0 + r * (box + label_h) + label_h
        d.text((mm(bx + 1), mm(by - label_h + 0.6)), f'{i+1:02d}', font=small, fill='black')
        d.text((mm(bx + 8), mm(by - label_h - 0.4)), letter, font=big, fill='black')
        L, T, R, B = mm(bx), mm(by), mm(bx + box), mm(by + box)
        for x in range(L, R, mm(2)):  # dashed cut line
            d.line([(x, T), (min(x + mm(1), R), T)], fill='black', width=3)
            d.line([(x, B), (min(x + mm(1), R), B)], fill='black', width=3)
        for y in range(T, B, mm(2)):
            d.line([(L, y), (L, min(y + mm(1), B))], fill='black', width=3)
            d.line([(R, y), (R, min(y + mm(1), B))], fill='black', width=3)
        d.text((mm(bx + box - 4.2), mm(by + box - 3)), f'{i+1:02d}', font=tiny, fill=(225, 225, 225))
    page.save(a.out, resolution=DPI)
    page.resize((W // 4, H // 4)).save(a.out.rsplit('.', 1)[0] + '_preview.png')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
