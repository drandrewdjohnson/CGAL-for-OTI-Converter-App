# OTI CGAL Service

Python service that does the robust mesh offset for denture-base generation
(voxel-SDF offset + reprojection). The browser app calls `/offset-shell`
instead of doing the offset in pure JS.

## Deploy on Render
1. Render dashboard → New → Web Service → connect this repo.
2. Settings:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Plan**: Free (or Starter for more RAM).
3. Deploy. Copy the URL.

## After deploy
1. Copy the service URL.
2. Paste it into `CGAL_SERVICE_URL` in `src/lib/cgalConfig.js`.
3. The app's "Generate Base" step routes through CGAL; falls back to JS if unreachable.
Once all four are committed, head to Render, connect CGAL-for-OTI-Converter-App, leave Root Directory blank, and use the build/start commands above.
