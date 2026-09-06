# Debug Session: ultralytics-access-denied

- Status: OPEN
- Symptom: `POST /api/disease-detection/predict` returns 500 with `[WinError 5] Access is denied: 'C:\Users\SURAJ\AppData\Roaming\Ultralytics'`
- Scope: Disease detection upload flow
- Goal: Identify the exact failing filesystem access and apply the smallest safe fix

## Hypotheses

1. Ultralytics tries to create or write its user config/cache under `%APPDATA%\Ultralytics`, and the process lacks permission there.
2. The app does not override Ultralytics writable directories, so the library falls back to a blocked Windows roaming profile path.
3. The failure happens during model initialization, not image inference, so every disease-detection request fails before prediction starts.
4. A secondary write path such as settings, cache, or runs output is also resolving under the same blocked location.

## Evidence Log

- Pre-fix log captured only `load:start`, with `appdata=C:\Users\SURAJ\AppData\Roaming` and no later import/init logs, which confirms the crash happened during `from ultralytics import YOLO`.
- Reproduced the failure with `POST /api/disease-detection/predict` using `uploads/test_leaf.jpg`; response was `500` with `[WinError 5] Access is denied: 'C:\Users\SURAJ\AppData\Roaming\Ultralytics'`.
- Inspected the installed Ultralytics package and confirmed [get_user_config_dir()](file:///C:/Users/SURAJ/AppData/Local/Programs/Python/Python311/Lib/site-packages/ultralytics/utils/__init__.py#L952-L992) honors the `YOLO_CONFIG_DIR` environment variable before defaulting to `AppData\Roaming\Ultralytics`.
- Post-fix logs show `yolo_config_dir=C:\Users\SURAJ\Downloads\AgroVision-AI-main\AgroVision-AI-main\.cache`, followed by `load:model-init`, `load:model-init-success`, and `predict:start`.
- Post-fix verification of `POST /api/disease-detection/predict` returned `200` with a prediction payload.

## Fix Plan

- Add minimal instrumentation around disease service/model loading.
- Reproduce the upload failure and capture the exact failing step.
- Apply the smallest configuration fix to redirect Ultralytics writable state into the project directory.
- Verify the endpoint with a real request.

## Conclusion

- Confirmed: Hypotheses 1 and 2.
- Confirmed in refined form: Hypothesis 3, but the failure occurs during Ultralytics import rather than during `YOLO(...)` model construction.
- Rejected: Hypothesis 4 for this incident; inference and downstream prediction run successfully once the config directory is redirected.
- Fix applied in [disease_service.py](file:///C:/Users/SURAJ/Downloads/AgroVision-AI-main/AgroVision-AI-main/ml/disease_service.py#L17-L153): create a project-local `.cache` directory and set `YOLO_CONFIG_DIR` before importing Ultralytics.
