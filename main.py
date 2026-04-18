from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
import shutil
import subprocess
import sys
from pathlib import Path

app = FastAPI()

BASE_DIR = Path("/home/ubuntu/metrabs-server")
UPLOAD_FOLDER = BASE_DIR / "uploads"
OUTPUT_FOLDER = BASE_DIR / "outputs"
RUN_SCRIPT = BASE_DIR / "models" / "metrabs" / "run.py"
MODEL_PATH = BASE_DIR / "models" / "metrabs" / "metrabs_multiperson_smpl"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_FOLDER)), name="outputs")


@app.get("/")
def home():
    return {"message": "MeTRAbs server running"}


def delete_all_files_in_folder(folder: Path):
    for file_path in folder.iterdir():
        if file_path.is_file():
            try:
                file_path.unlink()
                print(f"Deleted old file: {file_path}", flush=True)
            except Exception as e:
                print(f"Could not delete old file {file_path}: {e}", flush=True)


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    print("UPLOAD REQUEST RECEIVED", flush=True)
    print(f"filename: {file.filename}", flush=True)
    print(f"content_type: {file.content_type}", flush=True)

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    file_ext = Path(file.filename).suffix.lower()
    print(f"detected extension: {file_ext}", flush=True)

    if file_ext != ".mp4":
        raise HTTPException(
            status_code=400,
            detail=f"Only .mp4 files are allowed. Received: {file.filename}",
        )

    delete_all_files_in_folder(UPLOAD_FOLDER)
    delete_all_files_in_folder(OUTPUT_FOLDER)

    input_path = UPLOAD_FOLDER / file.filename
    output_path = OUTPUT_FOLDER / "output_video_1.mp4"
    csv_path = OUTPUT_FOLDER / "output_file_1.csv"

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        print(f"Saved upload to: {input_path}", flush=True)
        print(f"Output video will be: {output_path}", flush=True)
        print(f"Output csv will be: {csv_path}", flush=True)

        result = subprocess.run(
            [
                sys.executable,
                str(RUN_SCRIPT),
                "--video",
                str(input_path),
                "--out",
                str(output_path),
                "--csv",
                str(csv_path),
                "--model",
                str(MODEL_PATH),
            ],
            capture_output=True,
            text=True,
            cwd=str(BASE_DIR),
        )

        print("RUN.PY RETURNCODE:", result.returncode, flush=True)
        print("RUN.PY STDOUT:", flush=True)
        print(result.stdout, flush=True)
        print("RUN.PY STDERR:", flush=True)
        print(result.stderr, flush=True)

        if result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Pose estimation failed",
                    "returncode": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                },
            )

        if not output_path.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Processing finished but output video was not created: {output_path}",
            )

        if not csv_path.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Processing finished but CSV file was not created: {csv_path}",
            )

        return {
            "message": "Video processed successfully",
            "input_file": input_path.name,
            "output_file": output_path.name,
            "output_url": f"/outputs/{output_path.name}",
            "csv_file": csv_path.name,
            "csv_url": f"/outputs/{csv_path.name}",
        }

    finally:
        file.file.close()