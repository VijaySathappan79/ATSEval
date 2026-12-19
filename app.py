"""Compatibility entrypoint for running the ATS analysis API."""
import uvicorn

from ats_api.main import app

if __name__ == "__main__":
    uvicorn.run("ats_api.main:app", host="0.0.0.0", port=8000)
