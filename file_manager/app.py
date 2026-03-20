from contextlib import asynccontextmanager
from pathlib import Path

import xai_sdk
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

from xai_imagine.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.xai = xai_sdk.AsyncClient(api_key=settings.xai_api_key)
    yield


app = FastAPI(title="xAI File Manager", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return (Path(__file__).parent / "static" / "index.html").read_text()


@app.get("/api/files")
async def list_files(limit: int = 100, order: str = "desc", sort_by: str = "created_at"):
    result = await app.state.xai.files.list(limit=limit, order=order, sort_by=sort_by)
    files = result.data if hasattr(result, "data") else result
    return [
        {
            "id": f.id,
            "filename": f.filename,
            "size": f.size,
            "created_at": f.created_at,
        }
        for f in files
    ]


@app.post("/api/files")
async def upload_files(files: list[UploadFile]):
    created = []
    for upload in files:
        result = await app.state.xai.files.upload(upload.file, filename=upload.filename)
        created.append(
            {
                "id": result.id,
                "filename": result.filename,
                "size": result.size,
                "created_at": result.created_at,
            }
        )
    return created


@app.get("/api/files/{file_id}")
async def get_file(file_id: str):
    try:
        f = await app.state.xai.files.get(file_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"id": f.id, "filename": f.filename, "size": f.size, "created_at": f.created_at}


@app.delete("/api/files/{file_id}")
async def delete_file(file_id: str):
    try:
        await app.state.xai.files.delete(file_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"deleted": file_id}


@app.get("/api/files/{file_id}/content")
async def download_file(file_id: str):
    try:
        meta = await app.state.xai.files.get(file_id)
        data = await app.state.xai.files.content(file_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    filename = meta.filename
    import mimetypes

    content_type, _ = mimetypes.guess_type(filename)
    content_type = content_type or "application/octet-stream"

    body = data if isinstance(data, bytes) else await data.read()
    return Response(
        content=body,
        media_type=content_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
