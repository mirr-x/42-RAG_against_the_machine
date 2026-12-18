from fastAPI import APIRouter

api_router = APIRouter(prefix="/api/v1")

@api_router.post("")