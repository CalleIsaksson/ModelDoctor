"""Render a silent 30-second terminal demo from actual local PyTorch measurements."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn

from modeldoctor_client import watch


WIDTH, HEIGHT = 1280, 720
MINT = "#9AF0CC"
INK = "#E8F0EC"
SOFT = "#B1C6BF"
QUIET = "#78918A"
FRAME = "#182823"
BORDER = "#325549"


def measure():
    torch.manual_seed(7)
    model = nn.Sequential()
    model.add_module("encoder", nn.Linear(1, 1))
    with torch.no_grad():
        model.encoder.weight.fill_(.25)
        model.encoder.bias.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=.12)
    x = torch.linspace(-1., 1., 8).view(-1, 1)
    target = 2 * x + 3
    alerts, rows = [], []
    with watch(model, opt, mode="debug", expected_layers="encoder", on_alert=alerts.append):
        for step in range(1, 8):
            opt.zero_grad(set_to_none=True)
            layer = model.encoder
            pred = nn.functional.linear(x, layer.weight.detach(), layer.bias)
            loss = nn.functional.mse_loss(pred, target)
            loss.backward()
            weight, bias = layer.weight.detach().clone(), layer.bias.detach().clone()
            opt.step()
            rows.append(dict(step=step, loss=loss.item(), weight_changed=not torch.equal(weight, layer.weight),
                             bias_changed=not torch.equal(bias, layer.bias),
                             weight_grad=layer.weight.grad is not None, bias_grad=layer.bias.grad is not None))
    event, = alerts
    assert (event["code"], event["step"], event["parameter"]) == ("partial_missing_gradients", 3, "encoder.weight")
    assert all(not row["weight_changed"] and row["bias_changed"] for row in rows)
    assert all(a["loss"] > b["loss"] for a, b in zip(rows, rows[1:]))
    return rows, event


def card(rows, event, shown, font_dir):
    font = lambda file, size: ImageFont.truetype(str(font_dir / (file + ".ttf")), size)
    regular = lambda size: font("segoeui", size)
    bold = lambda size: font("segoeuib", size)
    mono = lambda size: font("consola", size)
    img = Image.new("RGB", (WIDTH, HEIGHT), "#0C1815")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((47, 42, 84, 79), radius=9, fill=MINT)
    draw.line([(54, 60), (60, 60), (65, 50), (70, 71), (75, 58), (79, 58)], fill="#09261C", width=3)
    draw.text((96, 42), "ModelDoctor", font=bold(25), fill=INK)
    draw.text((48, 106), "Loss is falling. Is the whole model learning?", font=bold(47), fill=INK)
    draw.text((50, 179), "A live PyTorch check on a deliberately disconnected encoder weight.", font=regular(24), fill=SOFT)
    panels = ((48, 246, 609, 605), (633, 246, 1232, 605))
    for panel in panels:
        draw.rounded_rectangle(panel, radius=18, fill=FRAME, outline=BORDER, width=2)
        draw.line((panel[0] + 1, 306, panel[2] - 1, 306), fill=BORDER, width=2)
    draw.text((72, 262), "Training log", font=bold(26), fill=INK)
    draw.text((658, 262), "ModelDoctor · local monitor", font=bold(26), fill=INK)

    selected = rows[:shown]
    for i, row in enumerate(selected):
        draw.text((74, 326 + 32 * i), f"step {row['step']:02d}    loss {row['loss']:.4f}",
                  font=mono(24), fill=MINT if i == len(selected) - 1 else SOFT)
    if shown == 0:
        draw.text((74, 330), ">>> with md.watch(model, optimizer):", font=mono(23), fill=SOFT)
        draw.text((74, 365), "Training starts", font=regular(22), fill=QUIET)
    if shown < event["step"]:
        draw.text((658, 333), "Checking optimizer updates…", font=mono(23), fill=SOFT)
        draw.text((658, 377), f"Observed steps   {shown}", font=mono(23), fill=QUIET)
    else:
        draw.text((658, 327), f"STEP {event['step']}   MISSING GRADIENT", font=bold(23), fill="#FFD29E")
        draw.text((658, 371), event["parameter"], font=mono(32), fill=MINT)
        draw.text((658, 425), "Weight gradient     missing for 3 steps", font=mono(21), fill=INK)
        draw.text((658, 458), "Encoder bias        still updating", font=mono(21), fill=INK)
        draw.text((658, 523), "First check", font=bold(21), fill=SOFT)
        draw.text((658, 554), "Inspect an accidental detach() call.", font=mono(22), fill=MINT)

    foot = "Run on one CPU or CUDA device · No server or uploads"
    if shown == len(rows):
        foot = "Try the PyTorch demo · github.com/CalleIsaksson/ModelDoctor"
    draw.text((50, 644), foot, font=regular(25), fill=SOFT)
    draw.rounded_rectangle((48, 696, 1232, 700), radius=2, fill=BORDER)
    if shown:
        draw.rounded_rectangle((48, 696, 48 + round(1184 * shown / len(rows)), 700), radius=2, fill=MINT)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--poster", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, required=True, help="Directory holding Segoe UI and Consolas fonts")
    args = parser.parse_args()
    rows, event = measure()
    duration = [4, 3, 3, 3, 3, 3, 3, 8]
    with TemporaryDirectory(dir=args.video.resolve().parent) as work:
        root = Path(work)
        manifest = []
        for i, seconds in enumerate(duration):
            name = f"stage{i}.png"
            frame = card(rows, event, i, args.font_dir)
            frame.save(root / name)
            manifest.extend((f"file {name}", f"duration {seconds}"))
        manifest.append(f"file stage{len(duration) - 1}.png")
        (root / "frames.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")
        card(rows, event, len(rows), args.font_dir).save(args.poster, optimize=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "concat",
                        "-safe", "1", "-i", str(root / "frames.txt"), "-vf", "fps=24", "-t", "30",
                        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        "-y", str(args.video)], check=True)


if __name__ == "__main__":
    main()
