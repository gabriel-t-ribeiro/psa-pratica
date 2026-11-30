# Webots simulation

**Author: Diana Baldaia.** A Webots world used to test the vision pipeline and the pan-tilt control loop without hardware. It is the latest version of her work (13 June 2026); the development history lives on the branches `mqtt_communication` and `webots_tests`.

## What is in the world

`webots/worlds/SimulationWorld.wbt` is a two-level loft with obstacles chosen to stress detection: a glass partition, a staircase and upper floor, a mirror, a tree, a sofa to sit on, and a box carried by one pedestrian.

| Controller | Behaviour |
|---|---|
| `trajectory_A` | Purple shirt: walks up and down the stairs |
| `trajectory_B` | Blue shirt: slows down next to the mirror |
| `trajectory_C` | Light blue shirt: circulates inside the separate room |
| `trajectory_D` | Black shirt: uses the stairs and sits down |
| `trajectory_box` + `box_controller` | Carries a box up and down the stairs |
| `record_pedestrian` | Keyboard-driven pedestrian used to record new trajectories (`trajeto_*.json`) |
| `send_images` | Pan-tilt camera (640×480, HFOV 0.9 rad): publishes JPEG frames on MQTT `Camera` and moves its motors from `Movement` |

The camera bridge uses the same incremental law as the physical unit: `pan -= dx · K_SERVO`, `tilt += dy · K_SERVO` with `K_SERVO = 0.05` rad, clamped to ±1.5 rad (pan) and ±1.0 rad (tilt). The [showcase](https://gabriel-t-ribeiro.github.io/psa-pratica/#explorer) analyses this loop: it is stable with a ×12 gain margin for one frame of delay.

## Run it

1. Install [Webots](https://cyberbotics.com) R2025a (the version the world was saved with) and a local MQTT broker such as [Mosquitto](https://mosquitto.org/download/).
2. Install the Python packages Webots' controllers need: `pip install paho-mqtt opencv-python numpy`.
3. Open `webots/worlds/SimulationWorld.wbt` in Webots and start the simulation.
4. Start the vision pipeline in MQTT mode from `visao/`:

```python
from person_tracker import PersonTracker
tracker = PersonTracker(conf_threshold=0.5, input_source="mqtt", use_mqtt_out=True)
```

Trajectory files are loaded relative to each controller, so the world runs from any checkout location (the original hard-coded Windows paths were replaced during the portfolio clean-up).
