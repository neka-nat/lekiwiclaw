"""Visual Jev (TypeSafe AI) detector for fast visual feedback on LeKiwi."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import typesafe_sdk
from typesafe_sdk import Box, Noul, TypeSafeClient

from lekiwiclaw.perception import Detection

_IMAGE_HEADERS = {"TypeSafe-Danger-Zone-Images": "true"}


def load_dotenv(path: Path = Path(".env")) -> None:
    """Populate os.environ from a local .env file without overriding existing vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


class JevDetector:
    """Persistent TypeSafe System-1 visual detector for LeKiwi cameras."""

    def __init__(
        self,
        *,
        target: str = "crumpled white tissue",
        container: str = "open cardboard box",
        env_path: Path = Path(".env"),
    ):
        load_dotenv(env_path)
        if not os.environ.get("TYPESAFE_API_KEY"):
            raise RuntimeError("TYPESAFE_API_KEY is not set in environment or .env.")
        self.target = target.strip()
        self.container = container.strip()
        self._client = TypeSafeClient()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "JevDetector":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @staticmethod
    def _encode_bgr(bgr: np.ndarray, quality: int = 80) -> typesafe_sdk.Image:
        ok, buf = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if not ok:
            raise RuntimeError("Failed to encode image to JPEG.")
        return typesafe_sdk.Image(buf.tobytes())

    def detect(
        self,
        bgr: np.ndarray,
        *,
        instructions: str,
        presence_question: str,
        min_noul: float = 0.55,
        min_conf: float = 0.50,
    ) -> Detection | None:
        h, w = bgr.shape[:2]
        img = self._encode_bgr(bgr)
        res = self._client.system_one(
            state=img,
            questions={
                "present": Noul(instructions=presence_question),
                "loc": Box(instructions=instructions),
            },
            extra_headers=_IMAGE_HEADERS,
        )
        present = res.answers["present"]
        loc = res.answers["loc"]
        if getattr(present, "noul", 0.0) < min_noul:
            return None
        box = getattr(loc, "box", None)
        conf = getattr(loc, "confidence", 0.0)
        if box is None or conf < min_conf:
            return None
        x1 = int(np.clip(box.left * w, 0, w - 1))
        y1 = int(np.clip(box.top * h, 0, h - 1))
        x2 = int(np.clip(box.right * w, x1 + 1, w))
        y2 = int(np.clip(box.bottom * h, y1 + 1, h))
        bw, bh = x2 - x1, y2 - y1
        return Detection(
            cx=x1 + bw / 2.0,
            cy=y1 + bh / 2.0,
            area=float(bw * bh),
            bbox=(x1, y1, bw, bh),
        )

    def detect_target_base(self, bgr: np.ndarray) -> Detection | None:
        return self.detect(
            bgr,
            presence_question=(
                f"Is there a {self.target} on the floor outside any {self.container}?"
            ),
            instructions=(
                f"Locate the {self.target} on the floor (not inside any {self.container})."
            ),
        )

    def detect_target_arm(self, bgr: np.ndarray) -> Detection | None:
        return self.detect(
            bgr,
            presence_question=(
                f"Is there a {self.target} on the floor (not held in the orange gripper)?"
            ),
            instructions=(
                f"Locate the {self.target} on the floor (ignore the orange gripper)."
            ),
        )

    def detect_container_base(self, bgr: np.ndarray) -> Detection | None:
        return self.detect(
            bgr,
            presence_question=f"Is there a {self.container} on the floor?",
            instructions=f"Locate the {self.container} on the floor.",
        )

    def verify_grasped(self, bgr_arm: np.ndarray, *, min_noul: float = 0.60) -> bool:
        img = self._encode_bgr(bgr_arm)
        res = self._client.system_one(
            state=img,
            questions={
                "holding": Noul(
                    instructions=(
                        f"Is the orange robot gripper currently holding a {self.target}?"
                    )
                )
            },
            extra_headers=_IMAGE_HEADERS,
        )
        return float(getattr(res.answers["holding"], "noul", 0.0)) >= min_noul
