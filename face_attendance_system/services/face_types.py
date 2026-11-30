from dataclasses import dataclass

@dataclass(frozen=True)
class FaceDetection:
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0

    def clamped(self, frame_width, frame_height):
        x1 = max(0, min(self.x, frame_width - 1))
        y1 = max(0, min(self.y, frame_height - 1))
        x2 = max(0, min(self.x + self.w, frame_width))
        y2 = max(0, min(self.y + self.h , frame_height))

        return FaceDetection(
            x=x1,
            y=y1,
            w=max(0, x2 - x1),
            h=max(0, y2 - y1),
            confidence=self.confidence,
        )

    @property
    def is_valid(self):
        return self.w > 0 and self.h > 0
        
