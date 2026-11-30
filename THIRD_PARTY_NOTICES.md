# Third-party provenance and unresolved licensing

No project license is assigned. Project contributors/institution must confirm copyright ownership and choose a code license before a public release. Dataset, model and software dependency permissions are separate decisions.

The research code uses PyTorch, NumPy, OpenCV, MediaPipe, Pillow and FFmpeg as dependencies; it does not vendor those runtime source trees. Review their respective upstream notices when packaging an application. FFmpeg licensing depends on the installed build/codecs. Observed environments are documented; this repository does not redistribute those environments or shared libraries.

The custom canonical-geometry parser follows MediaPipe's [geometry metadata schema](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_geometry/proto/geometry_pipeline_metadata.proto), [mesh schema](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/cc/vision/face_geometry/proto/mesh_3d.proto) and [canonical support metadata](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/geometry_pipeline_metadata_landmarks.pbtxt). MediaPipe repository code/metadata has [Apache-2.0 notices](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE). Preserve relevant upstream notices in any later asset distribution. The downloadable face-task bundle is a separate model asset; confirm coverage for its component models rather than assigning the project code license to it.

[Meta CCv2 terms](https://ai.meta.com/datasets/casual-conversations-v2-downloads/) govern dataset use/transfer; model rights and permission for this project's derivative assets require owner review. Raw media, participant IDs, raw landmark/feature records and full checkpoint metadata are excluded from public content. A private handover does not bypass applicable terms.

The closest audio literature work is cited in `docs/RELATED_WORK.md`; no paper text, model weights or proprietary podcast data are copied. All generated aggregate figures in this export are rendered from the project's aggregate evidence, without participant imagery.
