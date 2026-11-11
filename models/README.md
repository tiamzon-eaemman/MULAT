# models/ — downloaded model assets (NOT versioned)

## MediaPipe Face Landmarker bundle

| Item | Value |
|---|---|
| Expected location | `models/mediapipe/face_landmarker.task` (override with `paths.model_path` or `FUSECUE_FACE_LANDMARKER_MODEL`) |
| Official source | Google AI Edge — Face Landmarker guide: <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker> |
| Download URL (from that guide) | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task` |
| Variant | float16; the guide labels it "latest" with no numbered version |
| Contents (per guide) | BlazeFace short-range face detector (192×192 input), Face Mesh V2 landmark model (256×256 input, 478 3-D landmarks), blendshape model (52 scores) |
| Model cards | Linked from the guide (Face Mesh V2, BlazeFace short-range, Blendshape V2) |
| Licence | The guide page states CC BY 4.0 for page content and Apache 2.0 for code samples. **It does not state a licence for the model bundle itself.** Check the model cards and record the terms here before redistributing anything. |

Because the official URL is a moving `latest` alias, `scripts/download_model.py`
records the **SHA-256 checksum, file size and download date** in
`models/mediapipe/face_landmarker.provenance.json`. Report this checksum in the
thesis so the exact model can be identified.

```bash
python scripts/download_model.py            # downloads + writes provenance
python scripts/download_model.py --verify   # re-checks an existing file
```

If automatic download is blocked, download the file manually from the URL
above, place it at the expected location, and run `--verify` to write the
provenance record.
