"""Per-session shelf interaction and visual change detection."""
import json
import math

import cv2
import cupy as cp
import numpy as np
from shapely.geometry import Polygon, box as geometry_box
from cupyx.scipy.ndimage import uniform_filter

from .pose import PoseEngine

_DEFAULTS = {
    'hand_box_size': 80, 'wrist_overlap_threshold': 0.15,
    'person_overlap_threshold': 0.0, 'ssim_threshold': 0.985,
    'ssim_reference_area': 18763, 'reference_update_interval_seconds': 1.0,
    'event_cooldown_seconds': 1.0, 'report_no_change': False,
    'wrist_confidence': 0.5, 'fps': None,
}


def _parameters(config):
    params = dict(_DEFAULTS)
    values = config
    if not isinstance(values, dict):
        raise ValueError('config must be an object')
    unknown = set(values) - set(params)
    if unknown:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}')
    params.update(values)
    for key in params:
        if key == 'fps' and params[key] is None:
            continue
        if key == 'report_no_change':
            value = params[key]
            if not isinstance(value, bool):
                raise ValueError('report_no_change must be a boolean')
        else:
            try:
                params[key] = float(params[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{key} must be numeric') from exc
            if not math.isfinite(params[key]):
                raise ValueError(f'{key} must be finite')
    for key in ('wrist_overlap_threshold', 'person_overlap_threshold', 'ssim_threshold', 'wrist_confidence'):
        if not 0 <= params[key] <= 1:
            raise ValueError(f'{key} must be between 0 and 1')
    if params['fps'] is not None and params['fps'] <= 0:
        raise ValueError('fps must be positive')
    if params['hand_box_size'] <= 0 or params['ssim_reference_area'] <= 0:
        raise ValueError('hand_box_size and ssim_reference_area must be positive')
    for key in ('reference_update_interval_seconds', 'event_cooldown_seconds'):
        if params[key] < 0:
            raise ValueError(f'{key} must be nonnegative')
    return params


def _zones(raw):
    if isinstance(raw, dict):
        return [(str(name), value) for name, value in raw.items()]
    if isinstance(raw, list):
        return [(str(value.get('zone_name', value.get('name', value.get('zone_id', value.get('id', index))))), value)
                for index, value in enumerate(raw) if isinstance(value, dict)]
    raise ValueError('zones must be an object or list')


def _points(value, w, h):
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = value.get('points', value.get('polygon', []))
    while isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    points = []
    for point in value:
        if isinstance(point, dict):
            point = (point.get('x'), point.get('y'))
        x, y = float(point[0]), float(point[1])
        if 0 <= x <= 1 and 0 <= y <= 1:
            x, y = x * w, y * h
        points.append((int(x), int(y)))
    return points


def _ssim(reference, current, mask, win):
    """Match the reference tracker's uniform-window, sample-covariance SSIM."""
    a = reference.astype(cp.float64)
    b = current.astype(cp.float64)
    mean_a = uniform_filter(a, size=win, mode='reflect')
    mean_b = uniform_filter(b, size=win, mode='reflect')
    covariance_norm = (win * win) / (win * win - 1)
    var_a = covariance_norm * (uniform_filter(a * a, size=win, mode='reflect') - mean_a * mean_a)
    var_b = covariance_norm * (uniform_filter(b * b, size=win, mode='reflect') - mean_b * mean_b)
    cov = covariance_norm * (uniform_filter(a * b, size=win, mode='reflect') - mean_a * mean_b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    scores = ((2 * mean_a * mean_b + c1) * (2 * cov + c2) /
              ((mean_a * mean_a + mean_b * mean_b + c1) * (var_a + var_b + c2)))
    return float(scores[mask].mean().item())


class ShelfStateRuntime:
    def __init__(self, config):
        self.config = config
        self.sessions = {}
        self.engine = None
        model = config.get('model')
        pose = model.get('person_pose') if isinstance(model, dict) else None
        self.engine_path = pose.get('engine') if isinstance(pose, dict) else None
        if not isinstance(self.engine_path, str) or not self.engine_path:
            raise ValueError('config.model.person_pose.engine is required')
        self.size = config.get('input_size', [640, 640])
        if not isinstance(self.size, (list, tuple)) or len(self.size) != 2 or any(not isinstance(x, int) or x <= 0 for x in self.size):
            raise ValueError('input_size must be [height, width] with positive integers')
        self.confidence = float(config.get('confidence_threshold', 0.25))
        self.iou = float(config.get('iou_threshold', 0.7))
        if not 0 <= self.confidence <= 1 or not 0 <= self.iou <= 1:
            raise ValueError('confidence_threshold and iou_threshold must be between 0 and 1')
        self.device_id = int(config.get('device_id', 0))
        self.batch_size = config.get('batch_size', 8)
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')

    def create_session(self, session):
        sid = session['session_id']
        params = _parameters(session.get('config') or {})
        zones = _zones(session.get('zones') or {})
        if not zones:
            raise ValueError('At least one shelf zone is required')
        self.sessions[sid] = {'session': session, 'params': params, 'zones_input': zones,
                              'zones': None, 'shape': None, 'last_timestamp': None, 'last_sequence': None}

    def _build_zones(self, state, shape):
        h, w = shape[:2]
        zones = {}
        for name, data in state['zones_input']:
            if not isinstance(data, dict):
                raise ValueError(f'Zone {name} must be an object')
            if name in zones:
                raise ValueError(f'Duplicate zone name: {name}')
            pts = _points(data.get('polygon', data.get('points', [])), w, h)
            if len(pts) < 3:
                raise ValueError(f'Zone {name} needs at least three points')
            poly = Polygon(pts)
            if not poly.is_valid or poly.area <= 0:
                raise ValueError(f'Zone {name} has an invalid polygon')
            x, y, rw, rh = cv2.boundingRect(np.asarray(pts, dtype=np.int32))
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + rw), min(h, y + rh)
            if x1 >= x2 or y1 >= y2:
                raise ValueError(f'Zone {name} is outside the frame')
            mask = np.zeros((y2-y1, x2-x1), np.uint8)
            cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32) - [x1, y1]], 255)
            area = int(np.count_nonzero(mask))
            if not area:
                raise ValueError(f'Zone {name} has no pixels in the frame')
            zones[name] = {'zone_id': data.get('zone_id', data.get('id')), 'polygon': poly, 'points': pts, 'roi': (x1, y1, x2, y2),
                           'area': area, 'gpu_mask': cp.asarray(mask != 0), 'reference': None, 'reference_at': 0,
                           'interaction': False, 'last_event': None, 'changed': False, 'score': 1.0}
        state['zones'], state['shape'] = zones, tuple(shape[:2])

    @staticmethod
    def _overlap(boxes, poly, threshold):
        for x1, y1, x2, y2 in boxes:
            if x2 > x1 and y2 > y1:
                rect = geometry_box(x1, y1, x2, y2)
                if rect.intersection(poly).area / rect.area > threshold:
                    return True
        return False

    def process_frame(self, frame, session_ids):
        if not session_ids:
            return {}
        image = frame['image']
        if self.engine is None:
            self.engine = PoseEngine(self.engine_path, self.size, self.confidence, self.iou, self.device_id, self.batch_size)
        people, keypoints = self.engine.infer(image)
        gpu_image = cp.asarray(image)
        # OpenCV-compatible integer BGR-to-gray conversion on the GPU.
        bgr = gpu_image.astype(cp.int32)
        gray = ((bgr[:, :, 0] * 1868 + bgr[:, :, 1] * 9617 +
                 bgr[:, :, 2] * 4899 + 8192) >> 14).astype(cp.uint8)
        now = frame['timestamp_ns'] / 1e9
        results = {}
        for sid in session_ids:
            state = self.sessions[sid]
            if state['session']['camera_id'] != frame['camera_id']:
                raise ValueError(f'Session {sid} does not belong to camera {frame["camera_id"]}')
            if (state['shape'] != tuple(image.shape[:2]) or
                (state['last_timestamp'] is not None and (now < state['last_timestamp'] or frame['sequence'] <= state['last_sequence']))):
                self._build_zones(state, image.shape)
            state['last_timestamp'], state['last_sequence'] = now, frame['sequence']
            p = state['params']; half = p['hand_box_size'] / 2
            wrists = []
            for person in keypoints:
                for index in (9, 10):
                    x, y, confidence = person[index]
                    if x > 0 and y > 0 and confidence >= p['wrist_confidence']:
                        wrists.append([x-half, y-half, x+half, y+half])
            boxes = [{'box': [int(v) for v in b], 'label': 'Person'} for b in people]
            boxes += [{'box': [int(v) for v in b], 'label': 'Wrist'} for b in wrists]
            events, snapshots = [], {}
            for name, zone in state['zones'].items():
                person_present = self._overlap(people, zone['polygon'], p['person_overlap_threshold'])
                wrist_present = self._overlap(wrists, zone['polygon'], p['wrist_overlap_threshold'])
                zone['interaction'] |= wrist_present
                x1, y1, x2, y2 = zone['roi']
                roi = cp.where(zone['gpu_mask'], gray[y1:y2, x1:x2], cp.uint8(0))
                if not person_present and not wrist_present:
                    if zone['reference'] is None:
                        zone['reference'], zone['reference_at'], zone['interaction'] = roi.copy(), now, False
                    elif zone['interaction']:
                        side = min(roi.shape)
                        score = 1.0
                        if side >= 3:
                            win = side if side % 2 else side - 1
                            score = _ssim(zone['reference'], roi, zone['gpu_mask'], win)
                        threshold = max(0.0, min(1.0, 1 - (1-p['ssim_threshold']) * math.sqrt(p['ssim_reference_area'] / zone['area'])))
                        zone['score'], zone['changed'] = score, score < threshold
                        if (zone['changed'] or p['report_no_change']) and (zone['last_event'] is None or now - zone['last_event'] >= p['event_cooldown_seconds']):
                            zone['last_event'] = now
                            events.append({'data': {'zone_id': zone['zone_id'], 'zone_name': name, 'status': 'changed' if zone['changed'] else 'no_change', 'similarity_score': score, 'threshold': threshold}, 'boxes': boxes})
                        zone['reference'], zone['reference_at'], zone['interaction'] = roi.copy(), now, False
                    elif p['reference_update_interval_seconds'] > 0 and now - zone['reference_at'] >= p['reference_update_interval_seconds']:
                        zone['reference'], zone['reference_at'] = roi.copy(), now
                snapshots[name] = {'zone_id': zone['zone_id'], 'polygon': [list(pt) for pt in zone['points']], 'changed': zone['changed'], 'person_present': person_present, 'wrist_present': wrist_present, 'similarity_score': zone['score']}
            results[sid] = {'snapshot': {'zones': snapshots, 'people': [{'box': b} for b in people], 'wrists': [{'box': b} for b in wrists]}, 'frame_boxes': boxes, 'events': events}
        return results

    def close_session(self, session_id):
        self.sessions.pop(session_id, None)

    def close(self):
        self.sessions.clear()
        self.engine = None
