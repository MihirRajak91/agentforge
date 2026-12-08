from fastapi import APIRouter

router = APIRouter()


@router.get("/live")
def liveness_probe():
    return {"status": "alive"}


@router.get("/ready")
def readiness_probe():
    return {"status": "ready"}
