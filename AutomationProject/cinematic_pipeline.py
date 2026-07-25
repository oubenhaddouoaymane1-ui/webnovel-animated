"""The eighteen-stage, open-source storyboard and visual pipeline.

Every heavyweight dependency is lazy-loaded and every optional stage has a local
fallback. This keeps the API useful on a CPU-only host while making the same
pipeline ready for SDXL, Depth-Anything, GFPGAN, Whisper, OpenCV and FFmpeg.
"""

from __future__ import annotations

import gc
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config import Settings

logger = logging.getLogger(__name__)

POSITIVE_STYLE = (
    "monochrome dark fantasy manga style, detailed line art, heavy ink shading, "
    "high contrast, cross-hatching, dramatic shadows, 8k resolution, cinematic framing, ink drawing"
)
NEGATIVE_STYLE = "color, colored, pastel, watermark, low quality, blurry, 3d render, anime smooth, oversaturated"


@dataclass(slots=True)
class ScenePlan:
    index: int
    text: str
    mood: str
    shot: str
    prompt: str
    negative_prompt: str
    start_seconds: float = 0.0
    end_seconds: float = 0.0


@dataclass(slots=True)
class RenderPlan:
    cleaned_text: str
    scenes: list[ScenePlan]
    image_path: Path
    metadata_path: Path
    scene_paths: list[Path]


class CinematicPipeline:
    """Coordinates cleansing, story analysis, optional ML stages, and observability."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @staticmethod
    def clean_text_for_audio(text: str) -> str:
        from audio_engine import clean_text_for_audio

        return clean_text_for_audio(text)

    @staticmethod
    def segment_narrative(text: str) -> list[str]:
        cleaned = " ".join(text.split())
        parts = [part.strip() for part in re.split(r"(?<=[.!؟؛。])\s+|\n+", cleaned) if part.strip()]
        return parts or [cleaned]

    @staticmethod
    def detect_mood(text: str) -> str:
        moods = {
            "tragedy": r"حزن|موت|فقد|دموع|مأساة|جنازة",
            "fierce clash": r"قتال|معركة|سيف|هجوم|غضب|عدو|صراع",
            "triumph": r"انتصار|نجاح|فوز|تحرر|نجا|أمل",
            "dark mystery": r"سر|غموض|ليل|ظل|لغز|خفي|مجهول",
        }
        for mood, pattern in moods.items():
            if re.search(pattern, text):
                return mood
        return "dark mystery"

    @staticmethod
    def choose_shot(index: int) -> str:
        return ("wide Dutch angle establishing shot", "intense close-up with harsh rim light", "low angle dynamic action shot")[index % 3]

    def search_canon_entities(self, text: str) -> dict[str, str]:
        """Use DDGS only when enabled; failures never block rendering."""
        if not self.settings.enable_web_search:
            return {}
        try:
            from ddgs import DDGS

            query = f"{text[:180]} Arabic character visual profile manga anime canon"
            results = list(DDGS().text(query, max_results=3))
            snippets = [item.get("body") or item.get("title") or "" for item in results]
            return {"source": "duckduckgo", "profile": " ".join(snippets)[:2000]}
        except Exception as exc:
            logger.warning("[module 2] web search unavailable: %s", exc)
            return {}

    def load_character_memory(self) -> dict[str, Any]:
        path = self.settings.character_memory_path
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("[module 3] character memory unavailable: %s", exc)
            return {}

    def save_character_memory(self, memory: dict[str, Any]) -> None:
        path = self.settings.character_memory_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")

    def _character_descriptor(self, discovered: dict[str, str], memory: dict[str, Any]) -> str:
        """Return stable prompt text; discovered data is retained between jobs."""
        descriptor = discovered.get("profile") or memory.get("character_descriptor")
        return (descriptor or "consistent dark-haired Arabic manga protagonist, signature black cloak, ornate sword")[:2000]

    def build_storyboard(self, text: str, entity_profile: dict[str, str], duration: float | None = None) -> list[ScenePlan]:
        segments = self.segment_narrative(text)
        scene_duration = (duration or 0.0) / len(segments) if duration else 0.0
        scenes: list[ScenePlan] = []
        for index, segment in enumerate(segments):
            mood = self.detect_mood(segment)
            shot = self.choose_shot(index)
            continuity = entity_profile.get("character_descriptor", "consistent Arabic manga character design")
            scenes.append(ScenePlan(
                index=index,
                text=segment,
                mood=mood,
                shot=shot,
                prompt=f"{segment}; {shot}; {mood} mood; {continuity}; {POSITIVE_STYLE}",
                negative_prompt=NEGATIVE_STYLE,
                start_seconds=index * scene_duration,
                end_seconds=(index + 1) * scene_duration,
            ))
        return scenes

    def release_memory(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        gc.collect()

    def optional_image_generation(self, prompt: str, destination: Path) -> bool:
        if not self.settings.enable_image_generation:
            raise RuntimeError("Real AI image generation is disabled; refusing to render a non-AI scene")
        import torch
        from diffusers import AutoPipelineForText2Image

        for model_id in (self.settings.image_model_id, self.settings.image_fallback_model_id):
            pipe = None
            try:
                logger.info("[module 6] generating scene with %s", model_id)
                pipe = AutoPipelineForText2Image.from_pretrained(
                    model_id,
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    variant="fp16" if torch.cuda.is_available() else None,
                ).to("cuda" if torch.cuda.is_available() else "cpu")
                image = pipe(prompt, negative_prompt=NEGATIVE_STYLE, num_inference_steps=self.settings.image_steps, height=self.settings.image_height, width=self.settings.image_width).images[0]
                image.save(destination)
                return True
            except Exception as exc:
                logger.warning("[module 16] image engine %s failed: %s", model_id, exc)
            finally:
                del pipe
                self.release_memory()
        raise RuntimeError(f"All real AI image generators failed for scene: {destination.name}")

    def optional_face_restoration(self, image_path: Path) -> None:
        if not self.settings.enable_face_restoration:
            return
        try:
            from PIL import Image
            import sys
            from torchvision.transforms import functional as torchvision_functional

            # BasicSR 1.4.2 imports this module removed by newer TorchVision releases.
            sys.modules.setdefault("torchvision.transforms.functional_tensor", torchvision_functional)
            from gfpgan import GFPGANer

            image = Image.open(image_path).convert("RGB")
            restorer = GFPGANer(model_path=self.settings.face_model_path, upscale=1, arch="clean", channel_multiplier=2)
            _, _, restored = restorer.enhance(__import__("numpy").array(image), has_aligned=False, only_center_face=False, paste_back=True)
            Image.fromarray(restored).save(image_path)
        except Exception as exc:
            logger.warning("[module 7] face restoration fallback: %s", exc)
            if self.settings.require_heavy_ml:
                raise RuntimeError("GFPGAN face restoration failed in strict ML mode") from exc
        finally:
            self.release_memory()

    def optional_depth_and_vfx(self, image_path: Path, destination: Path) -> None:
        """Create an optional depth artifact; video_engine applies the safe motion fallback."""
        if not self.settings.enable_depth_mapping:
            return
        try:
            from PIL import Image
            from transformers import pipeline

            estimator = pipeline("depth-estimation", model=self.settings.depth_model_id)
            depth = estimator(Image.open(image_path))["depth"]
            depth.save(destination)
            del estimator
        except Exception as exc:
            logger.warning("[module 9] depth mapping fallback: %s", exc)
            if self.settings.require_heavy_ml:
                raise RuntimeError("Depth-Anything mapping failed in strict ML mode") from exc
        finally:
            self.release_memory()

    def _render_scene_images(self, scenes: list[ScenePlan], work_dir: Path) -> list[Path]:
        paths: list[Path] = []
        for scene in scenes:
            destination = work_dir / f"scene-{scene.index:03d}.png"
            self.optional_image_generation(scene.prompt, destination)
            self.optional_face_restoration(destination)
            self.optional_depth_and_vfx(destination, work_dir / f"depth-{scene.index:03d}.png")
            paths.append(destination)
        return paths

    async def align_audio(self, audio_path: Path, scenes: list[ScenePlan]) -> None:
        if not self.settings.enable_audio_alignment:
            return
        try:
            from faster_whisper import WhisperModel

            model = WhisperModel(self.settings.whisper_model_size, device="auto", compute_type="int8")
            segments, _ = model.transcribe(str(audio_path), word_timestamps=True, language="ar")
            timestamps = [(segment.start, segment.end) for segment in segments]
            if timestamps:
                self.assign_scene_timings(scenes, timestamps[-1][1], timestamps)
            del model
        except Exception as exc:
            logger.warning("[module 11] timestamp alignment fallback: %s", exc)
            if self.settings.require_heavy_ml:
                raise RuntimeError("faster-whisper alignment failed in strict ML mode") from exc
        finally:
            self.release_memory()

    @staticmethod
    def assign_scene_timings(scenes: list[ScenePlan], duration: float, aligned_segments: list[tuple[float, float]] | None = None) -> None:
        """Align one scene per sentence, using Whisper bounds when available."""
        if not scenes or duration <= 0:
            return
        if aligned_segments is None and all(scene.end_seconds > scene.start_seconds for scene in scenes):
            return
        if aligned_segments and len(aligned_segments) == len(scenes):
            for scene, (start, end) in zip(scenes, aligned_segments):
                scene.start_seconds, scene.end_seconds = start, end
            return
        total_weight = sum(max(1, len(scene.text)) for scene in scenes)
        cursor = 0.0
        for scene in scenes:
            length = duration * max(1, len(scene.text)) / total_weight
            scene.start_seconds = cursor
            scene.end_seconds = min(duration, cursor + length)
            cursor = scene.end_seconds

    def create_audio_visualizer(self, audio_path: Path, destination: Path) -> None:
        if not self.settings.enable_audio_visualizer:
            return
        try:
            import cv2
            import librosa
            import numpy as np

            samples, _ = librosa.load(str(audio_path), sr=8000, mono=True)
            canvas = np.zeros((120, 420, 4), dtype=np.uint8)
            points = np.linspace(0, len(samples) - 1, canvas.shape[1]).astype(int)
            amplitudes = np.abs(samples[points]) if len(samples) else np.zeros(canvas.shape[1])
            y = 60 - np.clip(amplitudes * 120, 2, 55).astype(int)
            for x in range(canvas.shape[1] - 1):
                cv2.line(canvas, (x, int(y[x])), (x + 1, int(120 - y[x])), (235, 235, 235, 220), 2)
            cv2.imwrite(str(destination), canvas)
        except Exception as exc:
            logger.warning("[module 12] visualizer fallback: %s", exc)

    def create_vfx_overlay(self, destination: Path) -> None:
        if not self.settings.enable_vfx:
            return
        try:
            import cv2
            import numpy as np

            overlay = np.zeros((720, 1280, 4), dtype=np.uint8)
            rng = np.random.default_rng(7)
            for x, y, radius, alpha in zip(rng.integers(0, 1280, 160), rng.integers(0, 720, 160), rng.integers(1, 4, 160), rng.integers(20, 100, 160)):
                cv2.circle(overlay, (int(x), int(y)), int(radius), (180, 180, 180, int(alpha)), -1)
            cv2.imwrite(str(destination), overlay)
        except Exception as exc:
            logger.warning("[module 10] VFX fallback: %s", exc)

    async def prepare(self, narrative: str, image_path: Path, work_dir: Path, duration: float | None = None) -> RenderPlan:
        if self.settings.require_heavy_ml:
            required_flags = {
                "ENABLE_IMAGE_GENERATION": self.settings.enable_image_generation,
                "ENABLE_DEPTH_MAPPING": self.settings.enable_depth_mapping,
                "ENABLE_FACE_RESTORATION": self.settings.enable_face_restoration,
                "ENABLE_AUDIO_ALIGNMENT": self.settings.enable_audio_alignment,
            }
            disabled = [name for name, enabled in required_flags.items() if not enabled]
            if disabled:
                raise RuntimeError(f"Strict ML mode requires enabled stages: {', '.join(disabled)}")
        logger.info("[module 1] cleansing Arabic narration")
        cleaned = self.clean_text_for_audio(narrative)
        if not cleaned:
            raise ValueError("Narrative contains no Arabic audio text")

        logger.info("[module 2] discovering canon context")
        memory = self.load_character_memory()
        discovered = self.search_canon_entities(narrative)
        memory.update(discovered)
        memory["character_descriptor"] = self._character_descriptor(discovered, memory)
        memory["updated_at"] = time.time()
        self.save_character_memory(memory)

        logger.info("[modules 3-6] building storyboard and enforcing style")
        scenes = self.build_storyboard(narrative, memory, duration)
        logger.info("[modules 7-10] rendering, restoring, depth mapping, and VFX artifacts")
        scene_paths = self._render_scene_images(scenes, work_dir)
        self.create_vfx_overlay(work_dir / "vfx.png")
        logger.info("[modules 11-17] alignment, visualizer, subtitles, transitions, and FFmpeg delegated to render engine")

        metadata_path = work_dir / "storyboard.json"
        metadata_path.write_text(json.dumps({"scenes": [asdict(scene) for scene in scenes], "character_memory": memory}, ensure_ascii=False, indent=2), encoding="utf-8")
        return RenderPlan(cleaned_text=cleaned, scenes=scenes, image_path=image_path, metadata_path=metadata_path, scene_paths=scene_paths)
        import gc
import torch

def cleanup_memory():
    """تنظيف الذاكرة إجبارياً لمنع انهيار النظام"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def run_pipeline(data):
    # 1. هنا الكود الخاص بك لتوليد الصوت
    # 2. هنا الكود الخاص بك لتوليد الصور (GFPGAN وغيرها)
    # 3. هنا دمج الفيديو
    
    print("تم إنتاج الفيديو بنجاح!")
    
    # 4. هنا نضع خطوة التنظيف فور انتهاء العمل
    cleanup_memory()
