import cv2
import numpy as np
import supervision as sv

from tqdm import tqdm
from ultralytics import YOLO
from supervision.assets import VideoAssets, download_assets
from collections import defaultdict, deque

# ── Config ────────────────────────────────────────────────────────────────────
SOURCE_VIDEO_PATH = "vehicles.mp4"
TARGET_VIDEO_PATH = "vehicles-result.mp4"
CONFIDENCE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5
MODEL_NAME = "yolov8n.pt"
MODEL_RESOLUTION = 1280

# ── Download test video if needed ─────────────────────────────────────────────
download_assets(VideoAssets.VEHICLES)

# ── Source ROI in image space (pixels) and real-world target dimensions ───────
# These 4 points define a trapezoid on the road in the source video.
# Mapped to a rectangle of TARGET_WIDTH x TARGET_HEIGHT metres.
SOURCE = np.array([
    [1252, 787],
    [2298, 803],
    [5039, 2159],
    [-550, 2159]
])

TARGET_WIDTH = 25   # metres
TARGET_HEIGHT = 250  # metres

TARGET = np.array([
    [0, 0],
    [TARGET_WIDTH - 1, 0],
    [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
    [0, TARGET_HEIGHT - 1],
])


# ── Perspective transformer ───────────────────────────────────────────────────
class ViewTransformer:
    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        self.m = cv2.getPerspectiveTransform(
            source.astype(np.float32),
            target.astype(np.float32)
        )

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points
        reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(reshaped, self.m)
        return transformed.reshape(-1, 2)


# ── Model + video setup ───────────────────────────────────────────────────────
model = YOLO(MODEL_NAME)
video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
frame_generator = sv.get_video_frames_generator(SOURCE_VIDEO_PATH)

# ── Tracker ───────────────────────────────────────────────────────────────────
byte_track = sv.ByteTrack(
    frame_rate=video_info.fps,
    track_activation_threshold=CONFIDENCE_THRESHOLD
)

# ── Annotators ────────────────────────────────────────────────────────────────
thickness = sv.calculate_optimal_line_thickness(video_info.resolution_wh)
text_scale = sv.calculate_optimal_text_scale(video_info.resolution_wh)

box_annotator   = sv.BoxAnnotator(thickness=thickness)
label_annotator = sv.LabelAnnotator(
    text_scale=text_scale,
    text_thickness=thickness,
    text_position=sv.Position.BOTTOM_CENTER
)
trace_annotator = sv.TraceAnnotator(
    thickness=thickness,
    trace_length=video_info.fps * 2,
    position=sv.Position.BOTTOM_CENTER
)

# ── Zone + transformer ────────────────────────────────────────────────────────
polygon_zone     = sv.PolygonZone(polygon=SOURCE)
view_transformer = ViewTransformer(source=SOURCE, target=TARGET)

# ── Rolling coordinate history (1-second window) ──────────────────────────────
coordinates = defaultdict(lambda: deque(maxlen=video_info.fps))

# ── Main loop ─────────────────────────────────────────────────────────────────
with sv.VideoSink(TARGET_VIDEO_PATH, video_info) as sink:
    for frame in tqdm(frame_generator, total=video_info.total_frames):

        result = model(frame, imgsz=MODEL_RESOLUTION, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)

        # filter by confidence and exclude pedestrians (class 0 = person)
        detections = detections[detections.confidence > CONFIDENCE_THRESHOLD]
        detections = detections[detections.class_id != 0]

        # keep only detections inside the road zone
        detections = detections[polygon_zone.trigger(detections)]

        # non-max suppression
        detections = detections.with_nms(IOU_THRESHOLD)

        # update tracker
        detections = byte_track.update_with_detections(detections=detections)

        # get bottom-centre anchor points and transform to real-world coords
        points = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        points = view_transformer.transform_points(points).astype(int)

        # accumulate y-coordinates per track
        for tracker_id, [_, y] in zip(detections.tracker_id, points):
            coordinates[tracker_id].append(y)

        # build speed labels
        labels = []
        for tracker_id, confidence in zip(detections.tracker_id, detections.confidence):
            if len(coordinates[tracker_id]) < video_info.fps / 2:
                labels.append(f"#{tracker_id} {confidence:.2f}")
            else:
                coord_start = coordinates[tracker_id][-1]
                coord_end   = coordinates[tracker_id][0]
                distance    = abs(coord_start - coord_end)
                time        = len(coordinates[tracker_id]) / video_info.fps
                speed       = distance / time * 3.6
                labels.append(f"#{tracker_id} {int(speed)} km/h {confidence:.2f}")

        # annotate and write frame
        annotated = frame.copy()
        annotated = trace_annotator.annotate(scene=annotated, detections=detections)
        annotated = box_annotator.annotate(scene=annotated, detections=detections)
        annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
        sink.write_frame(annotated)

print(f"Done — output saved to {TARGET_VIDEO_PATH}")
