import base64
import shutil
import tempfile
from pathlib import Path

import httpx

from xai_imagine.config import settings


def enforce_mp4_extension(path: Path) -> Path:
    """Return a path guaranteed to have .mp4 extension.

    If the file already ends in .mp4 it is returned unchanged.
    Otherwise the file is copied to a temp location with the .mp4 suffix.
    """
    path = Path(path)
    if path.suffix.lower() == ".mp4":
        return path
    tmp = Path(tempfile.mktemp(suffix=".mp4", prefix=path.stem + "_"))
    shutil.copy2(path, tmp)
    return tmp


def file_to_base64(path: Path) -> str:
    """Read a file and return its contents as a base64-encoded string."""
    return base64.b64encode(Path(path).read_bytes()).decode("utf-8")


async def download_url_async(url: str) -> bytes:
    """Download raw bytes from *url* using a one-shot httpx client."""
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.content


def save_output(data: bytes, filename: str) -> Path:
    """Persist *data* to ``output_dir/filename``, creating the directory if needed."""
    out_dir = settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / filename
    dest.write_bytes(data)
    return dest
