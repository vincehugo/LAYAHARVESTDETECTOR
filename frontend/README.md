# Harvest Lens phone UI

Run the following PowerShell commands from `harvest-detector/frontend`. Install the frontend dependencies once while online.

```powershell
npm install
```

## Try the offline mock

```powershell
$env:VITE_USE_MOCK = "true"
npm run dev -- --host
```

Open **https://localhost:5173** on the laptop or **https://<laptop-LAN-IP>:5173** on a phone connected to its Wi-Fi or hotspot. Trust the local development certificate. The mock uses a bundled tomato-vine photo and fixture detections. The switch beside the shutter selects a sample, including damaged fruit and an empty frame. Uploaded photos in mock mode use the selected sample's verdicts.

## Use the real laptop backend

Start the project backend on the laptop at `127.0.0.1:8000`. Stop the mock dev server, then run the following from `frontend/`.

```powershell
$env:VITE_USE_MOCK = "false"
Remove-Item Env:VITE_MOCK -ErrorAction SilentlyContinue
npm run dev -- --host
```

Allow camera access or use the gallery button. If camera access is blocked, the shutter opens the phone's photo picker with the rear-camera capture hint. The Vite HTTPS proxy forwards same-origin requests to the laptop. Camera captures use JPEG frames up to 640 pixels on the long side at quality 0.7. Gallery scans retain the uploaded image for threshold changes and local feedback. Live detection and captures use `/api/detect`. The captured result shows one outline per fruit and optional numbered damage spots. Settings controls the thresholds and overlay. Details lists linked scores, and **Wrong?** saves a correction on the laptop. The existing two-model Photo Review remains available at `/?view=outlines`.

History keeps up to 20 recent scans in this browser and drops the oldest when storage fills. Delete a photo from its result or its history row. Undo is available for five seconds or until the next capture starts. The fourth navigation item opens the field guide. All fonts, icons and images ship locally. The production service worker caches the app shell on its first visit. Real inference needs a local connection to the laptop.

## Verify the frontend

```powershell
npm test
npm run lint
npm run build
npm run preview -- --host
```

The vine photograph is a locally bundled generated sample. Other bundled tomato and chili fixtures are from CC BY 4.0 Roboflow exports. [Tomato dataset](https://universe.roboflow.com/ahmad-bayu-pamungkas-pzsgc/tomato-ripeness-detector) · [Chili dataset](https://universe.roboflow.com/chili-kvuxo/chilli_pepper_1000) · [License](https://creativecommons.org/licenses/by/4.0/)

