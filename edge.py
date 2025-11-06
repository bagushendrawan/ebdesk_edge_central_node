#!/usr/bin/env python3
"""
Regional object-counting edge node for the NestJS central service.

- Loads a YOLO model and polygon ROI configuration (default paths under
  `central/weights` and `central/region_config`).
- Streams telemetry to the central `/ingest` endpoint, including `count_delta`,
  `occupancy`, optional `frame` previews, and per-minute analytics snapshots
  suitable for charting.
- Responds to `/edges/{id}/poll` commands, notably `stream_control`, so the
  central UI can turn video streaming on only when an operator views the feed.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import logging
import signal
import socket
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import os
import cv2
import requests
from ultralytics import solutions
from pathlib import Path

from edge_types import EdgeOptions, EdgeState
from edge_utils import utc_now, apply_region_config, build_region_labels, configure_logging

ENGINE_DIR = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE_DIR) not in sys.path:
  sys.path.insert(0, str(ENGINE_DIR))
import edge_node.edge_utils as edge_utils  # type: ignore

DEFAULT_BASE_URL = "http://localhost:3112"
DEFAULT_POLL_INTERVAL = 0.05
DEFAULT_HEARTBEAT_INTERVAL = 3.0
DEFAULT_TELEMETRY_INTERVAL = 0.05
DEFAULT_VIDEO_QUALITY = 75
DEFAULT_VIDEO_FPS_FALLBACK = 25.0
DEFAULT_ANALYTICS_INTERVAL = 30.0
DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parents[2]
    / "central"
    / "weights"
    / "visdrone_yolo.pt"
)
DEFAULT_REGION_CONFIG_PATH: Optional[str] = None
DEFAULT_CONFIG_CACHE_PATH = str(
    Path(__file__).resolve().parent / "edge_config_cache.json"
)

class AnalyticsTracker:
  def __init__(self, window_minutes: int = 60) -> None:
    self.window_minutes = window_minutes
    self.total_counts: Dict[datetime, int] = {}
    self.per_region_class: Dict[str, Dict[str, Dict[datetime, int]]] = defaultdict(
        lambda: defaultdict(dict)
    )

  def _normalize(self, timestamp: datetime) -> datetime:
    return timestamp.replace(second=0, microsecond=0, tzinfo=timezone.utc)

  def bump_total(self, timestamp: datetime, increment: int = 1) -> None:
    key = self._normalize(timestamp)
    self.total_counts[key] = self.total_counts.get(key, 0) + increment

  def bump_class(self, timestamp: datetime, region_id: str, class_name: str, increment: int = 1) -> None:
    key = self._normalize(timestamp)
    class_counts = self.per_region_class[region_id][class_name]
    class_counts[key] = class_counts.get(key, 0) + increment

  def _prune(self, series: Dict[datetime, int], cutoff: datetime) -> Dict[datetime, int]:
    return {ts: count for ts, count in series.items() if ts >= cutoff}

  def snapshot(self, now: datetime) -> Dict[str, Any]:
    cutoff = now - timedelta(minutes=self.window_minutes)

    self.total_counts = self._prune(self.total_counts, cutoff)
    total_series = [
        {"minute": ts.isoformat(), "count": count}
        for ts, count in sorted(self.total_counts.items())
    ]

    per_region_class_series: Dict[str, Dict[str, list[Dict[str, Any]]]] = {}
    expired_regions: list[str] = []
    for region_id, class_map in self.per_region_class.items():
      region_payload: Dict[str, list[Dict[str, Any]]] = {}
      expired_classes: list[str] = []
      for class_name, class_series in class_map.items():
        pruned = self._prune(class_series, cutoff)
        if pruned:
          class_map[class_name] = pruned
          region_payload[class_name] = [
              {"minute": ts.isoformat(), "count": count}
              for ts, count in sorted(pruned.items())
          ]
        else:
          expired_classes.append(class_name)
      for class_name in expired_classes:
        class_map.pop(class_name, None)
      if region_payload:
        per_region_class_series[region_id] = region_payload
      else:
        expired_regions.append(region_id)
    for region_id in expired_regions:
      self.per_region_class.pop(region_id, None)

    return {
        "series": total_series,
        "per_region_class_series": per_region_class_series,
    }

class EdgeClient:
  def __init__(self, options: EdgeOptions) -> None:
    self.options = options
    self.base_url = options.base_url.rstrip("/")
    self.edge_id = options.edge_id
    self.edge_name = options.edge_name or options.edge_id
    self.session = requests.Session()
    self.log = logging.getLogger("edge")
    self.state = EdgeState(edge_id=self.edge_id, name=self.edge_name)
    self.poll_interval = options.poll_interval
    self.heartbeat_interval = options.heartbeat_interval
    self.telemetry_interval = options.telemetry_interval
    self._telemetry_user_override = options.telemetry_interval_user_override
    self.video_path = options.video_path
    self.video_quality = max(10, min(95, options.video_quality))
    self.analytics_interval = max(1.0, options.analytics_interval)
    self.model_path = options.model_path
    self.tracker = options.tracker
    self.use_tracker = options.use_tracker
    self.conf = options.conf
    self.iou = options.iou
    self.resize_scale = max(0.01, options.resize_scale)
    self.frame_interval = max(0.0, options.frame_interval)
    self.region_config_path = options.region_config_path
    self.config_cache_path = Path(options.config_cache_path).expanduser() if options.config_cache_path else None
    self.save_detections: bool = options.save_detections
    self.save_frames: bool = options.save_frames
    self.save_detections_remote: bool = options.save_detections_remote
    self.save_regions_count_remote : bool = options.save_regions_count_remote
    self.frame_save_path: str = (
    options.frame_save_path
    if options.frame_save_path
    else str(Path.cwd() / "edge_data" / self.edge_id / "frame")
    )
    # Create the directory if it doesn’t exist
    os.makedirs(self.frame_save_path, exist_ok=True)
    
    print(f"save_detections",options.save_detections)
    print(f"save_frames",options.save_frames)
    print(f"frame_save_path",options.frame_save_path)
    self.stream_enabled = False
    self._stop_event = threading.Event()

    self._video_capture = None
    self._video_fps = 0.0
    self._last_frame_sent = 0.0
    self._video_dimensions: Optional[tuple[int, int]] = None
    self._last_analytics_sent = 0.0
    self._analytics_tracker = AnalyticsTracker(window_minutes=120)
    self.regions_config: list[Dict[str, Any]] = []
    self.region_labels: Dict[str, str] = {}
    self.region_logic: Dict[str, str] = {}
    self.prev_totals: Dict[str, Dict[str, int]] = {}
    self.prev_occupancy: Dict[str, Dict[str, Any]] = {}
    self.prev_classwise: Dict[str, Dict[str, Dict[str, int]]] = {}
    self.counter: Optional[solutions.MultiRegionObjectCounterROI] = None


    if self.config_cache_path:
      try:
        self.config_cache_path.parent.mkdir(parents=True, exist_ok=True)
      except Exception as exc:
        self.log.warning("Unable to create config cache directory %s: %s", self.config_cache_path.parent, exc)
        self.config_cache_path = None

    if options.lat is not None:
      self.state.metadata["lat"] = options.lat
    if options.lng is not None:
      self.state.metadata["lng"] = options.lng
    if options.device:
      self.state.metadata["device"] = options.device
    if options.model_path:
      self.state.metadata["model"] = Path(options.model_path).name

    self._load_initial_regions()
    self._init_counter()
    self._load_cached_config()
    self._init_video_capture()

  # -------------------------------------------------------------------------- #
  # HTTP helpers
  # -------------------------------------------------------------------------- #

  def _url(self, path: str) -> str:
    if path.startswith("http://") or path.startswith("https://"):
      return path
    return f"{self.base_url}{path}"

  def _post(self, path: str, *, json_body: Optional[Dict[str, Any]] = None, params: Optional[Dict[str, Any]] = None) -> requests.Response:
    try:
      resp = self.session.post(self._url(path), json=json_body, params=params, timeout=5)
      resp.raise_for_status()
      return resp
    except Exception as exc:
      raise RuntimeError(f"POST {path} failed: {exc}") from exc

  # -------------------------------------------------------------------------- #
  # Lifecycle helpers
  # -------------------------------------------------------------------------- #

  def register_edge(self) -> None:
    payload: Dict[str, Any] = {
        "edgeId": self.edge_id,
        "name": self.edge_name,
    }
    if self.state.metadata:
      payload["metadata"] = self.state.metadata
    self.log.info("Registering edge %s at %s", self.edge_id, self.base_url)
    try:
      self._post("/edges/register", json_body=payload)
    except Exception as exc:
      self.log.error("Failed to register edge: %s", exc)
      raise

  def send_heartbeat(self) -> None:
    try:
      self._post(f"/edges/{self.edge_id}/heartbeat", json_body={})
    except Exception as exc:
      self.log.warning("Heartbeat failed: %s", exc)

  def poll(self) -> None:
    
    params: Dict[str, Any] = {}
    if self.state.current_config_version is not None:
      params["currentConfigVersion"] = self.state.current_config_version
    try:
      resp = self._post(f"/edges/{self.edge_id}/poll", json_body={}, params=params)
      
    except Exception as exc:
      self.log.warning("Polling failed: %s", exc)
      return
    payload = resp.json()
    if config := payload.get("config"):
      self.apply_config(config)
    for command in payload.get("commands", []):
      self.handle_command(command)

  def apply_config(self, config: Dict[str, Any]) -> None:
    version = config.get("version")
    payload = config.get("payload")
    self._apply_config_payload(payload, version, persist=True)

  def _apply_config_payload(self, payload: Any, version: Any, *, persist: bool) -> None:
    self.state.current_config_version = version
    self.state.config_payload = payload
    if not isinstance(payload, dict):
      self.log.warning(
          "Config payload must be an object; received %s", type(payload).__name__
      )
      if persist:
        self._persist_config_cache(version, payload)
      return

    pretty = json.dumps(payload, indent=2)
    self.log.info("Applied config v%s:\n%s", version, pretty)

    regions = payload.get("regions")
    if isinstance(regions, list):
      self._apply_region_config(regions)

    telemetry_interval = payload.get("telemetry_interval")
    if telemetry_interval is not None and not self._telemetry_user_override:
      try:
        self.telemetry_interval = max(0.01, float(telemetry_interval))
      except (TypeError, ValueError):
        self.log.warning("Invalid telemetry_interval in config: %s", telemetry_interval)

    analytics_interval = payload.get("analytics_interval")
    if analytics_interval is not None:
      try:
        self.analytics_interval = max(1.0, float(analytics_interval))
      except (TypeError, ValueError):
        self.log.warning("Invalid analytics_interval in config: %s", analytics_interval)

    conf_value = payload.get("conf")
    if conf_value is not None:
      try:
        self.conf = float(conf_value)
        if self.counter is not None:
          self.counter.conf = self.conf
      except (TypeError, ValueError):
        self.log.warning("Invalid conf in config: %s", conf_value)

    iou_value = payload.get("iou")
    if iou_value is not None:
      try:
        self.iou = float(iou_value)
        if self.counter is not None:
          self.counter.iou = self.iou
      except (TypeError, ValueError):
        self.log.warning("Invalid iou in config: %s", iou_value)

    if persist:
      self._persist_config_cache(version, payload)

  def _persist_config_cache(self, version: Any, payload: Any) -> None:
    if not self.config_cache_path or not isinstance(payload, dict):
      return
    try:
      cache_blob = {"version": version, "payload": payload}
      self.config_cache_path.write_text(json.dumps(cache_blob, indent=2), encoding="utf-8")
    except Exception as exc:
      self.log.warning("Failed to persist config cache to %s: %s", self.config_cache_path, exc)

  def _load_cached_config(self) -> None:
    if self.region_config_path:
      return
    if self.state.current_config_version is not None:
      return
    if not self.config_cache_path or not self.config_cache_path.exists():
      return
    try:
      cached = json.loads(self.config_cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
      self.log.warning("Failed to read cached config from %s: %s", self.config_cache_path, exc)
      return
    payload = cached.get("payload")
    version = cached.get("version")
    if not isinstance(payload, dict):
      self.log.warning("Cached config payload was not an object; ignoring cache")
      return
    self.log.info("Applying cached config v%s from %s", version, self.config_cache_path)
    self._apply_config_payload(payload, version, persist=False)

  def handle_command(self, command: Dict[str, Any]) -> None:
    cmd_id = command.get("id")
    cmd_type = command.get("type")
    payload = command.get("payload")
    self.log.info("Handling command %s (%s)", cmd_id, cmd_type)
    status = "acknowledged"
    result: Dict[str, Any] = {"received_at": utc_now()}
    try:
      if cmd_type == "ping":
        result["response"] = "pong"
      elif cmd_type == "update_metadata":
        self._update_metadata(payload)
        result["metadata"] = self.state.metadata
      elif cmd_type == "snapshot":
        telemetry_payload = {"type": "snapshot", "ts": utc_now(), "payload": payload or {}}
        self.send_telemetry(telemetry_payload)
        result["snapshot"] = "sent"
      elif cmd_type == "stream_control":
        enable_flag = False
        if isinstance(payload, dict):
          enable_flag = bool(payload.get("enable"))
        elif isinstance(payload, bool):
          enable_flag = payload
        self.stream_enabled = enable_flag
        if self.stream_enabled:
          self._last_frame_sent = 0.0
        result["stream_enabled"] = self.stream_enabled
        self.log.info("Stream control set to %s", "enabled" if self.stream_enabled else "disabled")
      else:
        self.log.info("No handler for command type '%s'", cmd_type)
        result["note"] = f"Unhandled command type {cmd_type}"
    except Exception as exc:
      status = "failed"
      result["error"] = str(exc)
      self.log.exception("Command %s failed", cmd_id)

    if cmd_id:
      self.ack_command(cmd_id, status=status, result=result)

  def _update_metadata(self, payload: Optional[Dict[str, Any]]) -> None:
    if not isinstance(payload, dict):
      raise ValueError("metadata payload must be an object")
    if "name" in payload and isinstance(payload["name"], str):
      self.state.name = payload["name"]
    self.state.metadata.update(payload)
    self.log.info("Updated metadata: %s", self.state.metadata)
    # Reflect the change upstream so dashboards/runtimes see it.
    register_payload: Dict[str, Any] = {"edgeId": self.edge_id, "metadata": self.state.metadata}
    if self.state.name:
      register_payload["name"] = self.state.name
    try:
      self._post("/edges/register", json_body=register_payload)
    except Exception as exc:
      self.log.debug("Failed to propagate metadata update (ignored): %s", exc)

  def ack_command(self, command_id: str, *, status: str, result: Dict[str, Any]) -> None:
    try:
      self._post(
          f"/edges/{self.edge_id}/commands/{command_id}/ack",
          json_body={"status": status, "result": result},
      )
    except Exception as exc:
      self.log.warning("Failed to ack command %s: %s", command_id, exc)

  def send_telemetry(self, body: Dict[str, Any]) -> None:
    headers = {"x-edge-id": self.edge_id}
    try:
      resp = self.session.post(
          self._url("/ingest"),
          json=body,
          headers=headers,
          timeout=5,
      )
      resp.raise_for_status()
    except Exception as exc:
      self.log.warning("Telemetry send failed: %s", exc)

  def _load_initial_regions(self) -> None:
    regions: list[Dict[str, Any]] = []
    if self.region_config_path:
      region_file = Path(self.region_config_path).expanduser()
      try:
        regions, _ = edge_utils.load_regions_config(region_file)
        self.log.info("Loaded %d regions from %s", len(regions), region_file)
      except FileNotFoundError:
        self.log.warning("Region config %s not found", region_file)
      except Exception as exc:
        self.log.warning("Failed to parse region config %s: %s", region_file, exc)
    normalized, logic_map = self._normalize_regions_input(regions or [])
    self._set_region_state(normalized, logic_map)

  def _init_counter(self) -> None:
    try:
      self.counter = solutions.MultiRegionObjectCounterROI(
          regions_config=self.regions_config or [],
          show=False,
          show_in=False,
          show_out=False,
          model=self.model_path,
          tracker=self.tracker if self.use_tracker else None,
          conf=self.conf,
          iou=self.iou,
          device=self.options.device,
          use_tracker=self.use_tracker,
          verbose=False,
      )
      apply_region_config(self.counter, self.regions_config)
    except Exception as exc:
      self.log.exception("Failed to initialise counter: %s", exc)
      self.counter = None

  def _apply_region_config(self, regions: list[Dict[str, Any]]) -> None:
    normalized, logic_map = self._normalize_regions_input(regions or [])
    self._set_region_state(normalized, logic_map)
    self.prev_totals.clear()
    self.prev_occupancy.clear()
    self.prev_classwise.clear()
    self._analytics_tracker = AnalyticsTracker(window_minutes=120)
    if self.counter is not None:
      apply_region_config(self.counter, self.regions_config)
    else:
      self._init_counter()
    self.log.info("Region configuration applied (%d regions)", len(self.regions_config))

  def _set_region_state(self, regions: list[Dict[str, Any]], logic_map: Dict[str, str]) -> None:
    self.regions_config = regions or []
    self.region_logic = logic_map or {}
    self.region_labels = build_region_labels(self.regions_config)

  def _normalize_regions_input(self, regions: list[Dict[str, Any]]) -> Tuple[list[Dict[str, Any]], Dict[str, str]]:
    normalized: list[Dict[str, Any]] = []
    logic_map: Dict[str, str] = {}
    for idx, region in enumerate(regions or []):
      if not isinstance(region, dict):
        continue
      rid_raw = region.get("id")
      rid = str(rid_raw) if rid_raw is not None else f"region_{idx + 1}"
      label_raw = region.get("label")
      label = str(label_raw) if label_raw is not None else rid
      logic_raw = region.get("logic")
      logic = str(logic_raw).strip().lower() if isinstance(logic_raw, str) else "region_counting"
      if logic not in {"region_counting", "line_counting", "region_occupancy"}:
        logic = "region_counting"
      points = self._normalize_region_points(region.get("points"))
      if logic == "line_counting":
        if len(points) < 2:
          continue
        points = points[:2]
      else:
        if len(points) < 3:
          continue
      color = self._normalize_region_color(region.get("color"))
      allowed_classes = self._normalize_allowed_classes(region.get("allowed_classes"))
      normalized_entry = {
          k: copy.deepcopy(v)
          for k, v in region.items()
          if k not in {"id", "label", "points", "color", "allowed_classes"}
      }
      normalized_entry["id"] = rid
      normalized_entry["label"] = label
      normalized_entry["logic"] = logic
      normalized_entry["points"] = points
      normalized_entry["color"] = color
      if allowed_classes is not None:
        normalized_entry["allowed_classes"] = allowed_classes
      normalized.append(normalized_entry)
      logic_map[rid] = logic
    return normalized, logic_map

  def _normalize_region_points(self, raw_points: Any) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    if not isinstance(raw_points, (list, tuple)):
      return points
    for item in raw_points:
      x_val = None
      y_val = None
      if isinstance(item, dict):
        x_val = item.get("x")
        y_val = item.get("y")
      elif isinstance(item, (list, tuple)) and len(item) >= 2:
        x_val, y_val = item[0], item[1]
      if x_val is None or y_val is None:
        continue
      try:
        x_int = int(round(float(x_val)))
        y_int = int(round(float(y_val)))
      except (TypeError, ValueError):
        continue
      points.append((x_int, y_int))
    return points

  def _normalize_region_color(self, color_value: Any) -> tuple[int, int, int]:
    default = (104, 0, 123)
    if isinstance(color_value, str):
      cleaned = color_value.strip()
      if cleaned.startswith("#") and len(cleaned) in {7, 9}:
        return self._hex_to_bgr(cleaned)
    if isinstance(color_value, dict):
      b = self._clamp_channel(color_value.get("b"))
      g = self._clamp_channel(color_value.get("g"))
      r = self._clamp_channel(color_value.get("r"))
      if None not in (b, g, r):
        return (b or 0, g or 0, r or 0)
    if isinstance(color_value, (list, tuple)) and len(color_value) >= 3:
      try:
        bgr = tuple(int(self._clamp_channel(v) or 0) for v in color_value[:3])
        if len(bgr) == 3:
          return bgr  # already BGR ordering
      except (TypeError, ValueError):
        pass
    return default

  def _hex_to_bgr(self, hex_value: str) -> tuple[int, int, int]:
    cleaned = hex_value.strip().lstrip("#")
    if len(cleaned) not in {6, 8}:
      return (104, 0, 123)
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)

  def _clamp_channel(self, value: Any) -> Optional[int]:
    try:
      channel = int(round(float(value)))
    except (TypeError, ValueError):
      return None
    return max(0, min(255, channel))

  def _normalize_allowed_classes(self, allowed: Any) -> Optional[list[Any]]:
    if allowed is None:
      return None
    if isinstance(allowed, (list, tuple, set)):
      normalized: list[Any] = []
      for item in allowed:
        if isinstance(item, (str, int)):
          normalized.append(item)
      return normalized or None
    return None

  def _emit_startup_event(self) -> None:
    payload = {
        "type": "startup",
        "ts": utc_now(),
        "source": self.video_path or "0",
        "model": self.model_path,
        "use_tracker": self.use_tracker,
        "conf": self.conf,
        "iou": self.iou,
        "regions": self.regions_config,
        "config_version": self.state.current_config_version or 0,
        "name": self.edge_name,
        "lat": self.state.metadata.get("lat"),
        "lng": self.state.metadata.get("lng"),
    }
    self.send_telemetry(payload)
    
  def _save_frame(self, frame: Any, timestamp: datetime) -> None:
    if not self.save_frames:
        return
    save_dir = Path(
        self.frame_save_path
        or f"./edge_data/{self.edge_id}/frame"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}_frame.png"
    cv2.imwrite(str(save_dir / fname), frame)

  # -------------------------------------------------------------------------- #
  # Main loop
  # -------------------------------------------------------------------------- #

  def _init_video_capture(self) -> None:
    source = self.video_path
    print(f"Source {source}")
    if source is None:
      cap = cv2.VideoCapture(0)
      source_desc = "camera"
      if cap.isOpened():
        mjpeg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        if not cap.set(cv2.CAP_PROP_FOURCC, mjpeg_fourcc):
          self.log.debug("Unable to force MJPEG capture; camera may fall back to default format")
    else:
      video_file = Path(source).expanduser()
      if not video_file.exists():
        self.log.warning("Video path %s does not exist; analytics only", video_file)
        self.video_path = None
        return
      cap = cv2.VideoCapture(str(video_file))
      source_desc = str(video_file)
    if not cap.isOpened():
      self.log.warning("Failed to open video source %s; analytics only", source_desc)
      self.video_path = None
      return
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
      fps = DEFAULT_VIDEO_FPS_FALLBACK
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    self._video_capture = cap
    self._video_fps = fps
    self._video_dimensions = (width, height) if width > 0 and height > 0 else None
    if not self._telemetry_user_override and fps > 0:
      self.telemetry_interval = max(1.0 / fps, 0.01)
    self.log.info(
        "Video source ready from %s (fps=%.2f, size=%sx%s, interval=%.3fs)",
        source_desc,
        fps,
        width or "?",
        height or "?",
        self.telemetry_interval,
    )

  def run(self) -> None:
    self.register_edge()
    self._emit_startup_event()
    last_heartbeat = 0.0
    self.log.info("Edge loop started (edge_id=%s)", self.edge_id)

    while not self._stop_event.is_set():
      loop_start = time.time()
      self.poll()
      now_dt = datetime.now(timezone.utc)
      
      self._process_cycle(now_dt)
      now = time.time()
      
      if now - last_heartbeat >= self.heartbeat_interval:
        self.send_heartbeat()
        last_heartbeat = now

      elapsed = time.time() - loop_start
      wait_time = max(0.0, self.poll_interval - elapsed)
      self._stop_event.wait(wait_time)
      
      if self.frame_interval > 0:
        time.sleep(self.frame_interval)

    self.log.info("Edge loop stopped")

  def stop(self) -> None:
    self._stop_event.set()
    if self._video_capture is not None:
      try:
        self._video_capture.release()
      except Exception:
        pass

  def _process_cycle(self, now_dt: datetime) -> None:
    if self.counter is None:
      print(f"Self Counter is None")
      return
    frame, h, w = self._read_frame()
    if frame is None:
      # print(f"Frame is None")
      return

    try:
      results = self.counter(frame)
      detections: list[dict[str, Any]] = []
      if self.save_detections or self.save_frames:
          for box, track_id, cls_idx, conf in zip(
              getattr(self.counter, "boxes", []),
              getattr(self.counter, "track_ids", []),
              getattr(self.counter, "clss", []),
              getattr(self.counter, "confs", []),
          ):
              bbox = box.tolist() if hasattr(box, "tolist") else list(box)
              detections.append(
                  {
                      "edgeId": self.edge_id,
                      "bbox": bbox,
                      "className": self.counter.names[int(cls_idx)],
                      "trackId": int(track_id),
                      "confidence": float(conf),
                      "timestamp": now_dt.isoformat(),
                  }
              )
      
      if detections and self.save_detections_remote:
        for det in detections:
            self._post_detection(
                {
                    "edgeId": det["edgeId"],
                    "bbox": det["bbox"],
                    "className": det["className"],
                    "trackId": det["trackId"],
                    "confidence": det["confidence"],
                    "timestamp": det["timestamp"],
                    "width": w,
                    "height": h
                }
            )
      
    except Exception as exc:
      self.log.exception("Inference failed: %s", exc)
      return
    annotated = results.plot_im
    extras = getattr(results, "extra", {}) or {}
    # print(f"Extras : {extras}")
    per_region_counts = extras.get("per_region_counts") or {}
    
    per_region_occupancy = extras.get("per_region_occupancy") or {}

    generated_count_events = self._handle_counts(now_dt, per_region_counts)
    
    if self.save_regions_count_remote:
      for event in generated_count_events:
          self._post_region_event(
              "/regions/count-delta",
              { **event, "edgeId": self.edge_id },
          )
        
    generated_count_occupancies = self._handle_occupancy(now_dt, per_region_occupancy)
    
    if self.save_regions_count_remote:
      for event in generated_count_occupancies:
        self._post_region_event(
            "/regions/occupancy",
            { **event, "edgeId": self.edge_id },
        )

    current_time = time.time()
    if current_time - self._last_analytics_sent >= self.analytics_interval:
      self._send_analytics_snapshot(now_dt)
      self._last_analytics_sent = current_time
      
    if self.save_frames:
      self._save_frame(frame, now_dt)
    
    if self.stream_enabled and annotated is not None:
      self._maybe_stream_frame(annotated, now_dt)

  def _read_frame(self) -> Optional[Any]:
    if self._video_capture is None:
        return None, None, None

    ok, frame = self._video_capture.read()
    if not ok:
        self._video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self._video_capture.read()
        if not ok:
            self.log.warning("Unable to read frame from %s", self.video_path or "camera")
            return None, None, None

    # Initialize default dimensions
    h, w = frame.shape[:2]
    new_h, new_w = h, w

    # Apply resizing if needed
    if self.resize_scale != 1.0:
        new_w = max(1, int(w * self.resize_scale))
        new_h = max(1, int(h * self.resize_scale))
        frame = cv2.resize(frame, (new_w, new_h))

    self._video_dimensions = (new_w, new_h)
    return frame, new_h, new_w


  def _handle_counts(self, now_dt: datetime, per_region_counts: Dict[str, Any]) -> None:
    events_list = []
    for rid_raw, data in per_region_counts.items():
      rid = str(rid_raw)
      totals = data.get("totals", {}) or {}
      prev = self.prev_totals.get(rid, {"IN": 0, "OUT": 0})
      current_in = int(totals.get("IN", 0))
      current_out = int(totals.get("OUT", 0))
      delta_in = max(0, current_in - prev.get("IN", 0))
      delta_out = max(0, current_out - prev.get("OUT", 0))
      logic = self.region_logic.get(rid, "region_counting")

      classwise = data.get("classwise") if isinstance(data.get("classwise"), dict) else {}
      prev_class = self.prev_classwise.setdefault(rid, {})
      for class_name_raw, class_counts in classwise.items():
        if not isinstance(class_counts, dict):
          continue
        class_name = str(class_name_raw)
        prev_class_counts = prev_class.get(class_name, {"IN": 0, "OUT": 0})
        class_in = int(class_counts.get("IN", 0))
        delta_class_in = max(0, class_in - prev_class_counts.get("IN", 0))
        if delta_class_in > 0 and logic != "region_occupancy":
          self._analytics_tracker.bump_class(now_dt, rid, class_name, delta_class_in)
        prev_class[class_name] = {
            "IN": class_in,
            "OUT": int(class_counts.get("OUT", 0)),
        }
      self.prev_classwise[rid] = prev_class
      self.prev_totals[rid] = {"IN": current_in, "OUT": current_out}

      if logic == "region_occupancy":
        continue

      if delta_in > 0 or delta_out > 0:
        payload_event: Dict[str, Any] = {
            "delta": {"IN": delta_in, "OUT": delta_out},
            "totals": {"IN": current_in, "OUT": current_out},
        }
        if isinstance(classwise, dict):
          payload_event["classwise"] = {str(k): v for k, v in classwise.items()}
        event = {
            "type": "count_delta",
            "ts": now_dt.isoformat(),
            "region_id": rid,
            "region_label": self.region_labels.get(rid, rid),
            "region_logic": logic,
            "payload": payload_event,
        }
        events_list.append(event)
        self.send_telemetry(event)
        if delta_in > 0:
          self._analytics_tracker.bump_total(now_dt, delta_in)

    return events_list
  
  def _handle_occupancy(self, now_dt: datetime, per_region_occupancy: Dict[str, Any]) -> None:
    occupancies_list = []
    for rid_raw, occ in per_region_occupancy.items():
      rid = str(rid_raw)
      logic = self.region_logic.get(rid, "region_counting")
      current_total = int(occ.get("total", 0))
      classwise_raw = occ.get("classwise", {})
      current_classwise = {
          str(k): v for k, v in (classwise_raw.items() if isinstance(classwise_raw, dict) else [])
      }
      prev_info = self.prev_occupancy.get(rid)
      if prev_info and prev_info.get("total") == current_total and prev_info.get("classwise") == current_classwise:
        continue
      payload = {
          "total": current_total,
          "classwise": current_classwise,
      }
      event = {
          "type": "occupancy",
          "ts": now_dt.isoformat(),
          "region_id": rid,
          "region_label": self.region_labels.get(rid, rid),
          "region_logic": logic,
          "payload": payload,
      }
      occupancies_list.append(event)
      self.send_telemetry(event)
      self.prev_occupancy[rid] = {
          "total": current_total,
          "classwise": copy.deepcopy(current_classwise),
      }

    return occupancies_list
  
  def _maybe_stream_frame(self, frame: Any, now_dt: datetime) -> None:
    now = time.time()
    if self.telemetry_interval > 0 and now - self._last_frame_sent < self.telemetry_interval:
      return
    if frame is None:
      return
    encode_ok, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(self.video_quality)],
    )
    if not encode_ok:
      self.log.warning("Failed to encode frame for %s", self.edge_id)
      return
    image_b64 = base64.b64encode(buffer).decode("ascii")
    width, height = self._video_dimensions or (frame.shape[1], frame.shape[0])
    fps_val = self._video_fps if self._video_fps > 0 else 0.0
    frame_event = {
        "type": "frame",
        "ts": now_dt.isoformat(),
        "payload": {
            "image": f"data:image/jpeg;base64,{image_b64}",
            "width": width,
            "height": height,
            "fps": fps_val,
        },
    }
    
    self.send_telemetry(frame_event)
    self._last_frame_sent = now
    
  def _post_region_event(self, path: str, payload: dict[str, Any]) -> None:
    try:
      resp = self.session.post(
          self._url(path),
          json=payload,
          timeout=3,
      )
      resp.raise_for_status()
    except Exception as exc:
      self.log.warning("Failed to post %s: %s", path, exc)

  def _send_analytics_snapshot(self, now_dt: datetime) -> None:
    snapshot = self._analytics_tracker.snapshot(now_dt)
    series = snapshot.get("series", [])
    per_region_class_series = snapshot.get("per_region_class_series", {})
    if not series and not per_region_class_series:
      return
    analytics_event = {
        "type": "analytics",
        "ts": now_dt.isoformat(),
        "payload": {
            "series": series,
            "per_region_class_series": per_region_class_series,
            "region_labels": {
                rid: self.region_labels.get(rid, rid)
                for rid in per_region_class_series.keys()
            },
            "region_logic": {
                rid: self.region_logic.get(rid, "region_counting")
                for rid in per_region_class_series.keys()
            },
        },
    }
    self.send_telemetry(analytics_event)

  def _post_detection(self, payload: dict[str, Any]) -> None:
    try:
      resp = self.session.post(
          self._url("/detections"),
          json=payload,
          timeout=3,
      )
      resp.raise_for_status()
    except Exception as exc:
      self.log.warning("POST /detections failed: %s", exc)

def parse_args() -> EdgeOptions:
  parser = argparse.ArgumentParser(description="Edge node client for the central service.")
  parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Central service base URL.")
  parser.add_argument("--edge-id", help="Unique identifier for this edge node.")
  parser.add_argument("--edge-name", help="Friendly display name for this edge.")
  parser.add_argument("--lat", type=float, help="Latitude metadata for the edge.")
  parser.add_argument("--lng", type=float, help="Longitude metadata for the edge.")
  parser.add_argument("--device", default="cpu", help="Device to run inference on (e.g. cpu, cuda).")
  parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to the YOLO weights file.")
  parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker configuration file (optional).")
  parser.add_argument("--use-tracker", action="store_true", default=True, help="Enable object tracking (default).")
  parser.add_argument("--no-use-tracker", action="store_false", dest="use_tracker", help="Disable object tracking.")
  parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
  parser.add_argument("--iou", type=float, default=0.35, help="Detection IoU threshold.")
  parser.add_argument(
      "--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL, help="Seconds between poll requests.",
  )
  parser.add_argument(
      "--heartbeat-interval",
      type=float,
      default=DEFAULT_HEARTBEAT_INTERVAL,
      help="Seconds between heartbeat events.",
  )
  parser.add_argument(
      "--telemetry-interval",
      type=float,
      help="Seconds between telemetry pushes (auto derived from video FPS if omitted).",
  )
  parser.add_argument("--video-path", help="Path to an MP4 file to loop as the live stream.")
  parser.add_argument(
      "--video-quality",
      type=int,
      default=DEFAULT_VIDEO_QUALITY,
      help="JPEG quality (10-95) for encoded frames.",
  )
  parser.add_argument(
      "--analytics-interval",
      type=float,
      default=DEFAULT_ANALYTICS_INTERVAL,
      help="Seconds between analytics snapshots.",
  )
  parser.add_argument(
      "--resize-scale",
      type=float,
      default=1.0,
      help="Scale factor applied to frames before inference (e.g. 0.5).",
  )
  parser.add_argument(
      "--frame-interval",
      type=float,
      default=0.0,
      help="Optional delay in seconds between processed frames.",
  )
  parser.add_argument(
      "--region-config",
      default=DEFAULT_REGION_CONFIG_PATH,
      help="Optional Label Studio region configuration JSON to load locally before central config sync.",
  )
  parser.add_argument(
      "--config-cache",
      default=DEFAULT_CONFIG_CACHE_PATH,
      help="Path used to persist the latest applied config payload for offline restarts.",
  )
  parser.add_argument(
      "--log-level",
      default="INFO",
      choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
      help="Logging verbosity.",
  )
  
  parser.add_argument("--save-detections", action="store_true", help="Persist detections to Postgres.")
  parser.add_argument("--no-save-detections", dest="save_detections", action="store_false")
  parser.set_defaults(save_detections=False)

  parser.add_argument("--save-frames", action="store_true", help="Write processed frames to disk.")
  parser.add_argument("--no-save-frames", dest="save_frames", action="store_false")
  parser.set_defaults(save_frames=False)
  
  parser.add_argument("--save-detections-remote", action="store_true", help="Write processed frames to disk.")
  parser.add_argument("--no-save-detections-remote", dest="save_detections_remote", action="store_false")
  parser.set_defaults(save_detections_remote=False)
  
  parser.add_argument("--save-regions-count-remote", action="store_true", help="Write processed frames to disk.")
  parser.add_argument("--no-save-regions-count-remote", dest="save_regions_count_remote", action="store_false")
  parser.set_defaults(save_regions_count_remote=False)

  parser.add_argument("--frame-save-path", help="Folder for saved frames (default ./edge_data/{edge}/frame).")
  args = parser.parse_args()

  edge_id = args.edge_id or socket.gethostname() or "edge-node"
  telemetry_override = args.telemetry_interval is not None
  telemetry_interval = args.telemetry_interval if telemetry_override else DEFAULT_TELEMETRY_INTERVAL

  return EdgeOptions(
      base_url=args.base_url,
      edge_id=edge_id,
      edge_name=args.edge_name,
      lat=args.lat,
      lng=args.lng,
      device=args.device,
      model_path=args.model_path,
      tracker=args.tracker,
      use_tracker=args.use_tracker,
      conf=args.conf,
      iou=args.iou,
      poll_interval=args.poll_interval,
      heartbeat_interval=args.heartbeat_interval,
      telemetry_interval=telemetry_interval,
      telemetry_interval_user_override=telemetry_override,
      video_path=args.video_path,
      resize_scale=args.resize_scale,
      frame_interval=args.frame_interval,
      video_quality=args.video_quality,
      analytics_interval=args.analytics_interval,
      region_config_path=args.region_config if args.region_config else None,
      config_cache_path=args.config_cache if args.config_cache else None,
      log_level=args.log_level,
      save_detections = args.save_detections,
      save_frames = args.save_frames,
      frame_save_path = args.frame_save_path,
      save_detections_remote= args.save_detections_remote,
      save_regions_count_remote= args.save_regions_count_remote
  )

def main() -> None:
  options = parse_args()
  configure_logging(options.log_level)
  client = EdgeClient(options)

  def handle_signal(signum: int, _frame: Any) -> None:  # type: ignore[valid-type]
    logging.getLogger("edge").info("Received signal %s; shutting down", signum)
    client.stop()

  signal.signal(signal.SIGINT, handle_signal)
  if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, handle_signal)

  try:
    client.run()
  except KeyboardInterrupt:
    handle_signal(signal.SIGINT, None)
  except Exception as exc:
    logging.getLogger("edge").exception("Edge crashed: %s", exc)
    sys.exit(1)

if __name__ == "__main__":
  main()
