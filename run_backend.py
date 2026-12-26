"""Launch the FastAPI backend on localhost."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "failure_forecaster.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
