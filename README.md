# Carinae: on-device shrimp disease detection

Shrimp farms lose $4–19 billion a year to disease outbreaks (White Spot Syndrome, Yellow Head
Disease, Taura Syndrome) that can kill a pond in 2 days or less. Carinae is a solar-powered buoy
with an underwater AI camera that flags shrimp showing visible disease signs, entirely offline.

Built for the Case Western Sears think[box] Embedded AI Microgrant by Azra Williams,
Mateo Hardy and Aron Matsuyama.

![Demo: a white-spot shrimp swims in, evidence builds, and an alert fires](demos/demo_alert.gif)

*Simulated demo (`demo.py --source sim`): the scene and detections come from a simulator, not a
trained model. It shows the alert rule, dashboard and saved evidence working end to end.*

Raspberry Pi 5 + Raspberry Pi AI Camera (Sony IMX500). The detector runs on the camera
sensor; the Pi decides when a disease sign persists long enough to alert, and saves each
alert with an annotated image and a JSON record. No internet connection is used.

| File | Runs on | Purpose |
| --- | --- | --- |
| `data.yaml` | laptop/Colab | Dataset config and the five classes |
| `train_and_export.py` | laptop/Colab | Train YOLOv8n, report test accuracy, export for IMX500 |
| `carinae_detect.py` | Pi 5 | Live detection, alert logic, evidence images, SQLite log, benchmark mode |
| `test_alert_policy.py` | anywhere | Unit tests for alert logic and output parsing (`python3 -m pytest -q`) |
| `demo.py` | any computer | Runs the alert pipeline on a simulated pond or replays real footage through a trained model; records a demo video |
| `overlay.py` | both | Dashboard drawn on demo videos |
| `demos/` | | Rendered simulation demo: video, GIF, keyframes, saved alerts |
| `carinae.service` | Pi 5 | systemd unit to start on boot |
| `requirements-pi.txt` | Pi 5 | apt packages |

## Quick start on the Pi

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y imx500-all python3-picamera2 python3-opencv python3-gpiozero python3-numpy
sudo reboot
imx500-package -i best_imx_model/packerOut.zip -o models/
python3 carinae_detect.py --model models/network.rpk --labels models/labels.txt --benchmark 60
python3 carinae_detect.py --model models/network.rpk --labels models/labels.txt --gpio-pin 17
```

Alerts land in `carinae_data/alerts/` (JPEG + JSON) and `carinae_data/carinae.db`.

## Demos

```bash
python3 demo.py --source sim                                   # simulated pond, labelled SIMULATION
python3 demo.py --source pond_clip.mp4 --weights best.pt       # real footage through your trained model
python3 carinae_detect.py --model models/network.rpk --labels models/labels.txt --record demo.mp4   # live on the Pi
```

`demos/demo_simulation.mp4` is a 40-second simulated run. Its detections come from the simulator, not a
trained model: it demonstrates the alert rule, the dashboard and the saved evidence, not model accuracy.
