from PIL import Image
import os

p = r"data\raw\lookalike_phenomena\sample"

tiffs = [f for f in os.listdir(p) if f.lower().endswith((".tif", ".tiff"))]

print("TIFF files in sample folder:", len(tiffs))

for f in tiffs[:3]:
    try:
        im = Image.open(os.path.join(p, f))
        print(f)
        print("  Size:", im.size)
        print("  Mode:", im.mode)
    except Exception as e:
        print(f, "ERROR:", e)
