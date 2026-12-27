"""Contact sheets for judging results by eye: python check.py FOLDER OUTDIR query..."""
import sys, time
from PIL import Image, ImageDraw
from search import Library
folder, out, *qs = sys.argv[1:]
t = time.time(); lib = Library(folder); print("clips", len(lib.clips), round(time.time()-t,1), "s")
t = time.time(); lib.embed(); print("embed", round(time.time()-t,1), "s")
ms = lib.moments(60); print("steady moments", len(ms), "from", len({m.path for m in ms}), "clips,", round(sum(m.end-m.start for m in ms)), "s of", round(sum(float(s["duration"]) for _,_,s in lib.clips)), "s")
W, H, N = 300, 169, 6
sheet = Image.new("RGB", (W*N, (H+18)*len(qs))); dr = ImageDraw.Draw(sheet)
for r, q in enumerate(qs):
    t = time.time(); res = lib.moments(0, q); dt = time.time()-t
    print(f"{q}: {dt:.2f}s", [f"{m.path.stem}@{m.best:.0f} {m.match:.3f}" for m in res[:N]])
    dr.text((4, r*(H+18)+3), q, fill="white")
    for c, m in enumerate(res[:N]): sheet.paste(Image.open(m.thumb).resize((W,H)), (c*W, r*(H+18)+18))
sheet.save(out + "/queries.jpg")
# strips of 4 consecutive source seconds: steadiest and shakiest
import numpy as np
from search import steadiness
rows = []
for p, d, s in lib.clips:
    st = steadiness(s["shake"]); f = int(s["fps"]*4)
    for a in range(0, len(st)-f+1, f): rows.append((st[a:a+f].mean(), p.stem, d, int(a/s["fps"])))
rows.sort(key=lambda x: -x[0])
sel = rows[:4] + rows[-4:]
sheet = Image.new("RGB", (W*4, (H+18)*8)); dr = ImageDraw.Draw(sheet)
for r, (v, name, d, sec) in enumerate(sel):
    dr.text((4, r*(H+18)+3), f"{name} {sec}s steady {v:.0f}", fill="white")
    for c in range(4): 
        f = d/f"{sec+c:05d}.jpg"
        if f.exists(): sheet.paste(Image.open(f).resize((W,H)), (c*W, r*(H+18)+18))
sheet.save(out + "/steady.jpg")
