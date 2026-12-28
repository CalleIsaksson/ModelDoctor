# Live monitor demo

The terminal cards show measurements from a deterministic PyTorch run. The demo bypasses the encoder weight during backward and still updates the bias. ModelDoctor names the disconnected weight at optimizer step three. The video is silent and 30 seconds long.

Install PyTorch, Pillow, imageio-ffmpeg and the local SDK. Regenerate the clip from the repository root with this command. Use a font folder containing Segoe UI and Consolas.

~~~powershell
python -m research.experiments.render_monitor_demo docs/media/modeldoctor-live-demo.mp4 --poster docs/media/modeldoctor-live-demo.png --font-dir C:/Windows/Fonts
~~~
