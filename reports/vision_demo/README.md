# Vision pipeline smoke demo

`external_bus_sample.jpg` is the generic Ultralytics COCO bus example image, not Bangkok CCTV footage and not a dataset sample. It was only used to verify that the detector can produce an annotated vehicle box. The expected result is one bus detection at confidence 0.8223; it says nothing about performance on Bangkok cameras or violation detection.

- `output/external_bus_sample_annotated.jpg`: the detection bbox.
- `output/external_bus_sample_detections.json`: machine-readable bbox and explicit null violation verdict.
- Additional smoke checks were run on synthetic darkened, occluded (black rectangle), and rotated copies in `/tmp`; these demonstrated review flags and are not stored as training/evaluation data.
