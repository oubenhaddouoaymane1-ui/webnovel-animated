import asyncio
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

# استدعاء المايسترو الخاص بك
from cinematic_pipeline import run_pipeline

app = FastAPI(title="WEBNOVEL ANIMATED API")


# نموذج استقبال البيانات القادمة من n8n
class NovelRequest(BaseModel):
  prompt: str
  instructions: dict = {}


@app.get("/")
def read_root():
  return {"status": "online", "message": "Server is running smoothly"}


@app.post("/generate-video")
async def generate_video(
    request: NovelRequest, background_tasks: BackgroundTasks
):
  try:
    # 1. إضافة عملية إنتاج الفيديو إلى الخلفية
    background_tasks.add_task(safe_pipeline_execution, request.dict())

    # 2. الرد الفوري المباشر على n8n بنجاح الاستلام (يمنع أخطاء 504 Timeout)
    return {
        "status": "success",
        "message": "Task received and processing started in background.",
    }
  except Exception as e:
    raise HTTPException(status_code=500, detail=str(e))


def safe_pipeline_execution(data: dict):
  """دالة الحماية: تقوم بتشغيل المايسترو ومحاصرة أي خطأ لتنظيف الذاكرة وعدم إسقاط الخادم"""
  try:
    print("🚀 [Pipeline] Starting novel animation processing...")
    # تشغيل الدالة الرئيسية في cinematic_pipeline.py
    run_pipeline(data)
    print("✅ [Pipeline] Video created successfully!")
  except Exception as err:
    print(f"❌ [Pipeline Error] Caught internal error safely: {err}")
