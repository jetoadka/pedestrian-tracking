import numpy as np
import supervision as sv


class PedestrianTracker:
    """
    A class that encapsulates the ByteTrack tracker for pedestrian tracking.
    Attributes:
        tracker (sv.ByteTrack): An instance of the ByteTrack tracker from the supervision library.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,  # Threshold for activating a new track
        lost_track_buffer: int = 30,  # Number of frames to keep a lost track before deleting it
        minimum_matching_threshold: float = 0.8,  # Minimum IoU threshold for matching detections to existing tracks
        frame_rate: int = 30,  # Frame rate of the video
    ):
        self.tracker = sv.ByteTrack(  # Initialize the ByteTrack tracker with the specified parameters
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=frame_rate,
        )

    def update(self, detections_df) -> list[dict]:
        """
        Update the tracker with new detections and return the tracked results.
        """

        # If there are no detections in the current frame, return an empty list
        if detections_df.empty:
            empty_det = sv.Detections.empty()
            self.tracker.update_with_detections(empty_det)
            return []

        # Convert the detections DataFrame to a format suitable for the tracker
        xyxy = detections_df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)
        confidence = detections_df["confidence"].to_numpy(dtype=np.float32)
        class_id = np.zeros(len(detections_df), dtype=np.int32)

        # Create a Detections object from the converted data
        detections = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)

        # Update the tracker with the new detections and get the tracked results
        tracked = self.tracker.update_with_detections(detections)

        # Convert the tracked results to a list of dictionaries and return it
        results = []
        if tracked.tracker_id is not None:
            for xyxy, confidence, tracker_id in zip(
                tracked.xyxy, tracked.confidence, tracked.tracker_id
            ):
                x1, y1, x2, y2 = xyxy
                results.append(
                    {
                        "local_track_id": int(tracker_id),
                        "x1": round(float(x1), 2),
                        "y1": round(float(y1), 2),
                        "w": round(float(x2 - x1), 2),
                        "h": round(float(y2 - y1), 2),
                        "conf": round(float(confidence), 4),
                    }
                )
        return results
