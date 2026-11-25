"""Compose a side-by-side explanatory video from re-rendered episodes (cap/render.py), one panel per episode.

usage: python cap/compose_video.py <spec.json> <out.mp4> [--lang ja|en]
spec.json (every text is either a string or {"ja": "...", "en": "..."}):
  {"title": ..., "fps": 20, "hold_end": 60, "speed": 2,
   "panels": [{"frames": "frames.npz", "name": ..., "sub": ...}, ...],
   "comments": [{"t0": 0, "t1": 40, "text": ...}, ...],      # shown in the bottom box; t in control steps (10 per second)
   "crop": [y0, y1, x0, x1],                                   # optional crop of the front camera frame (zoom)
   "stage_names": {"insert": {"ja": "...", "en": "..."}},      # optional names for the CaP stage shown under a panel
   "end_card": [line, ...]}                                    # shown for hold_end frames after the last step
speed: control steps per video frame (2 at 20 fps = 4x real time).
"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
W, H = 1440, 810
BG, FG, DIM = (18, 20, 24), (236, 238, 240), (150, 156, 164)
OK, NG, ACC = (88, 200, 120), (240, 96, 96), (255, 196, 64)
TEXT = {
    "ja": dict(time="時刻 {:5.1f} 秒", wrist="手先カメラ", pairs="組み付いた数 {}/{}", width="指の間隔 {:4.1f} mm", stage="実行中のコードの段: {}",
               ok="成功 ({:.1f} 秒)", ng="失敗 (時間切れ)", peg1="ペグ底の高さ {:+6.1f} mm   横ずれ {:5.1f} mm", peg2="向きの差 {:+6.1f}°  傾き {:4.1f}°"),
    "en": dict(time="time {:5.1f} s", wrist="wrist camera", pairs="assembled {}/{}", width="finger gap {:4.1f} mm", stage="code stage: {}",
               ok="success ({:.1f} s)", ng="failure (time-out)", peg1="peg bottom height {:+6.1f} mm   lateral {:5.1f} mm", peg2="yaw diff {:+6.1f} deg  tilt {:4.1f} deg"),
}
N_PAIRS = dict(one_leg=1, round_table=2, lamp=2, mug_rack=1, factory_peg_hole=1)


def font(size):
    return ImageFont.truetype(FONT, size, index=0)


F_TITLE, F_NAME, F_SUB, F_STAT, F_COMM, F_BIG = font(26), font(24), font(15), font(17), font(21), font(30)


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def peg_state(parts):
    """peg (part 0) against the hole plate (part 1): height of the peg's bottom above the plate's bottom along the hole
    axis (mm; 9 = standing on the plate, 0 = fully inserted), lateral offset (mm), yaw difference (deg), peg tilt (deg)."""
    P = np.asarray(parts).reshape(-1, 7)
    Rp, Rh = quat_R(P[0, 3:]), quat_R(P[1, 3:])
    d = P[0, :3] - P[1, :3]
    dz = float(d @ Rh[:, 2])
    lat = float(np.linalg.norm(d - dz * Rh[:, 2]))
    Rr = Rh.T @ Rp
    yaw = float(np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0])))
    tilt = float(np.degrees(np.arccos(np.clip(Rr[2, 2], -1, 1))))
    return dz * 1000, lat * 1000, yaw, tilt


def wrap_text(draw, text, fnt, width):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in (para.split(" ") if para.isascii() else list(para)):
            add = word + (" " if para.isascii() else "")
            if draw.textlength(cur + add, font=fnt) > width:
                lines.append(cur); cur = add
            else:
                cur += add
        lines.append(cur)
    return lines


def main(spec_path, out, lang="ja"):
    spec = json.load(open(spec_path)); L = TEXT[lang]
    tr = lambda x: x.get(lang, x.get("ja", "")) if isinstance(x, dict) else (x or "")
    panels = []
    for p in spec["panels"]:
        z = np.load(p["frames"], allow_pickle=True)
        panels.append(dict(name=tr(p["name"]), sub=tr(p.get("sub", "")), front=z["front"], wrist=z["wrist"], parts=z["parts"], width=z["width"],
                           stage=z["stage"] if "stage" in z.files else None, task=str(z["task"]),
                           rs=[int(x) for x in np.atleast_1d(z["reward_steps"]) if x >= 0], success=bool(z["success"]),
                           max_steps=int(z["max_steps"]) if "max_steps" in z.files else len(z["front"])))
    T = max(len(p["front"]) for p in panels)
    n = len(panels)
    pw = (W - 40 - 20 * (n - 1)) // n
    crop = spec.get("crop")
    fh0, fw0 = (crop[1] - crop[0], crop[3] - crop[2]) if crop else panels[0]["front"].shape[1:3]
    ih = min(int(pw * fh0 / fw0), 470)
    iw = int(ih * fw0 / fh0)
    top = 64
    wr = panels[0]["wrist"].shape[1:3]
    ww = int(iw * 0.34); wh = int(ww * wr[0] / wr[1])
    fps, speed = spec.get("fps", 20), spec.get("speed", 2)
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=2)
    stage_names = spec.get("stage_names", {})

    def frame(t, end=False):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
        d.text((20, 14), tr(spec["title"]), font=F_TITLE, fill=FG)
        d.text((W - 190, 20), L["time"].format(min(t, T - 1) / 10), font=F_STAT, fill=DIM)
        for k, p in enumerate(panels):
            x0 = 20 + k * (pw + 20) + (pw - iw) // 2
            tt = min(t, len(p["front"]) - 1)
            d.text((x0, top), p["name"], font=F_NAME, fill=ACC)
            d.text((x0, top + 32), p["sub"], font=F_SUB, fill=DIM)
            y0 = top + 58
            fr = p["front"][tt]
            if crop:
                fr = fr[crop[0]:crop[1], crop[2]:crop[3]]
            im.paste(Image.fromarray(fr).resize((iw, ih), Image.BICUBIC), (x0, y0))
            im.paste(Image.fromarray(p["wrist"][tt]).resize((ww, wh), Image.BILINEAR), (x0 + iw - ww - 4, y0 + ih - wh - 4))
            d.rectangle([x0 + iw - ww - 5, y0 + ih - wh - 5, x0 + iw - 4, y0 + ih - 4], outline=(200, 200, 200))
            d.rectangle([x0 + iw - ww - 5, y0 + ih - wh - 27, x0 + iw - ww + d.textlength(L["wrist"], font=F_SUB) + 6, y0 + ih - wh - 5], fill=BG)
            d.text((x0 + iw - ww, y0 + ih - wh - 26), L["wrist"], font=F_SUB, fill=(230, 230, 230))
            ys = y0 + ih + 8
            if p["task"] == "factory_peg_hole":
                dz, lat, yaw, tilt = peg_state(p["parts"][tt])
                d.text((x0, ys), L["peg1"].format(dz, lat), font=F_STAT, fill=FG)
                d.text((x0, ys + 24), L["peg2"].format(yaw, tilt) + "  " + L["width"].format(p["width"][tt] * 1000), font=F_STAT, fill=FG)
            else:
                d.text((x0, ys), L["pairs"].format(sum(1 for r in p["rs"] if r <= t), N_PAIRS.get(p["task"], len(p["rs"]) or 1))
                       + "   " + L["width"].format(p["width"][tt] * 1000), font=F_STAT, fill=FG)
            if p["stage"] is not None and any(str(x) for x in p["stage"]):
                s = str(p["stage"][tt]); d.text((x0, ys + 48), L["stage"].format(tr(stage_names.get(s, s))), font=F_STAT, fill=DIM)
            if p["success"] and p["rs"] and t >= p["rs"][-1]:
                d.rectangle([x0, y0, x0 + iw - 1, y0 + ih - 1], outline=OK, width=4)
                d.text((x0 + 10, y0 + 8), L["ok"].format(p["rs"][-1] / 10), font=F_BIG, fill=OK)
            elif not p["success"] and (end or t >= len(p["front"]) - 1):
                d.rectangle([x0, y0, x0 + iw - 1, y0 + ih - 1], outline=NG, width=4)
                d.text((x0 + 10, y0 + 8), L["ng"], font=F_BIG, fill=NG)
        yb = top + 58 + ih + 8 + 80
        d.rectangle([20, yb, W - 20, H - 14], outline=(70, 76, 84), fill=(28, 31, 37))
        if end and spec.get("end_card"):
            lines = [x for ln in spec["end_card"] for x in wrap_text(d, tr(ln), F_COMM, W - 80)]
        else:
            txt = "\n".join(tr(c["text"]) for c in spec.get("comments", []) if c["t0"] <= t < c["t1"])
            lines = wrap_text(d, txt, F_COMM, W - 80) if txt else []
        for i, ln in enumerate(lines[:6]):
            d.text((36, yb + 10 + i * 29), ln, font=F_COMM, fill=FG)
        return np.asarray(im)

    nf = 0
    for t in range(0, T, speed):
        writer.append_data(frame(t)); nf += 1
    last = frame(T - 1, end=True)
    for _ in range(spec.get("hold_end", 60)):
        writer.append_data(last); nf += 1
    writer.close()
    print("wrote", out, "frames", nf, "lang", lang)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--lang")]
    lang = "en" if any(a in ("--lang=en", "en") for a in sys.argv[3:]) else "ja"
    main(args[0], args[1], lang)
