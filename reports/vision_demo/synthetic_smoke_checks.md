# Synthetic smoke checks

These are artificial edits of a generic upstream bus image, not CCTV data or an accuracy benchmark. The dark frame is a 0.15 brightness multiplication, occlusion is a black rectangle over the bus, and tilt is a 12° rotation.

| Case | Vehicles detected | Review flags |
|---|---:|---|
| dark | 1 | low_light_review, possible_occlusion_or_shadow_review, low_contrast_or_glare_review |
| occluded | 1 | low_light_review, possible_occlusion_or_shadow_review |
| tilted_12deg | 1 | low_light_review |
