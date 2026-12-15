# Shelf state runtime

This external runtime implements shelf interaction and change detection using a TensorRT YOLO pose engine. Install the package in the core application's GPU environment and enable the `shelf.state` runtime entry point in its registry. Install a CuPy build matching the environment's CUDA version (for example, the appropriate `cupy-cuda12x` distribution), along with a compatible TensorRT installation. TensorRT engines are specific to their TensorRT/CUDA environment and GPU.

The engine must have one NCHW input and one **raw** YOLO pose output: batch size 8 by default, one person class, 17 keypoints with three values each, and 56 channels in `[batch, 56, N]` or `[batch, N, 56]` layout. Export without embedded NMS or Ultralytics metadata wrappers. Input is RGB, normalized to 0–1, letterboxed with 114 padding. Preprocessing, pose decoding and greedy NMS run on the GPU using CuPy and CUDA kernels. Grayscale conversion, zone masking, reference storage and SSIM also run on the GPU. Only selected boxes, keypoints and SSIM scores are transferred to the CPU for polygon operations and event logic. CPU frames are uploaded to the GPU; GPU frames are not downloaded. The package never retains borrowed frames.

Example registry entry (adapt the surrounding structure to the core registry):

```yaml
config:
  model:
    person_pose:
      engine: /models/yolov8s-pose.engine
  input_size: [640, 640]  # height, width; must match the engine or its dynamic profile
  device_id: 0
  batch_size: 8  # must match the engine or its dynamic profile
  confidence_threshold: 0.25
  iou_threshold: 0.7
```

Each session supplies at least one zone in `zones`, either a mapping of names to objects containing `polygon`, or a list of objects with `name` (or `id`) and `polygon`. A polygon is a list of `[x, y]` pairs or `{x, y}` objects. Coordinates in the range 0–1 are interpreted as normalized; other coordinates are pixels, as in the reference tracker. Zones are built for the frame dimensions and reset if dimensions change or timestamps/sequences move backwards.

Session `inference.config` contains these optional values directly:

| Key | Default | Meaning |
| --- | --- | --- |
| `fps` | unset | Requested frames per second; scheduled by the core |
| `hand_box_size` | 80 | Wrist box side length in pixels |
| `wrist_overlap_threshold` | 0.15 | Minimum fraction of wrist box inside a zone |
| `person_overlap_threshold` | 0.0 | Minimum fraction of person box inside a zone |
| `ssim_threshold` | 0.985 | Reference similarity threshold |
| `ssim_reference_area` | 18763 | Area used to adjust the threshold to the zone size |
| `reference_update_interval_seconds` | 1.0 | Idle reference refresh interval; 0 disables periodic refresh |
| `event_cooldown_seconds` | 1.0 | Minimum time between events for a zone |
| `report_no_change` | false | Also emit an event after interaction when no change is detected |
| `wrist_confidence` | 0.5 | Minimum YOLO keypoint confidence for a wrist |

An idle zone captures a reference. A wrist in the zone marks an interaction; once both the person and wrist leave, the runtime compares the masked grayscale zone with the reference and emits a `changed` event, or `no_change` when enabled. The reference is then refreshed. Frame timestamps drive intervals and cooldowns. Events contain zone name, status, similarity score and effective threshold; snapshots contain zone status and person/wrist boxes. The core controls event image and clip saving via its capability settings.

The pose engine supports batches of up to `batch_size` images, padding partial batches to the configured size. The current core `process_frame` interface supplies one frame at a time, so each call uses one batch slot; batching distinct frames requires a batch-capable core interface.

Example runtime session dictionary:

```json
{
  "session_id": "shelf-session-001",
  "camera_id": "camera-01",
  "capability": "shelf.state",
  "config": {"fps": 5, "ssim_threshold": 0.985, "report_no_change": true},
  "zones": {"shelf-1": {"polygon": [[0.1, 0.2], [0.45, 0.2], [0.45, 0.8], [0.1, 0.8]]}},
  "output": {"nonevent_metadata": true}
}
```
