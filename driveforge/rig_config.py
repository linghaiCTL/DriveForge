"""One explicit camera configuration shared by data, training and inference."""
import hashlib
import json
from pathlib import Path


def load_camera_rig(path, camera_keys, n_cameras_emb=16):
    if not path:
        return None
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if value.get('camera_keys') != list(camera_keys):
        raise ValueError('Camera rig order must exactly match --camera_keys')
    mapping = value.get('camera_view_mapping', {})
    if set(mapping) != set(camera_keys):
        raise ValueError('Camera rig must define every selected view ID')
    ids = list(mapping.values())
    if any(type(i) is not int or not 0 <= i < n_cameras_emb for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Camera IDs must be unique integers within the embedding table')
    prefix = value.get('camera_prefix_mapping', {})
    if set(prefix) != set(camera_keys) or any(not isinstance(p, str) or not p.strip() for p in prefix.values()):
        raise ValueError('Camera rig must define a nonempty prefix for every camera')
    graph_by_name = value.get('cross_view_neighbors', {})
    if set(graph_by_name) != set(camera_keys):
        raise ValueError('Camera rig must define every query in its attention graph')
    for camera, neighbors in graph_by_name.items():
        if not isinstance(neighbors, list) or any(not isinstance(n, str) for n in neighbors):
            raise ValueError('Camera neighbors must be a list of camera names')
        if camera in neighbors or len(set(neighbors)) != len(neighbors) or not set(neighbors) <= set(camera_keys):
            raise ValueError('Invalid duplicate, self, or unknown neighbor')
        if any(camera not in graph_by_name[n] for n in neighbors):
            raise ValueError('Camera overlap graph must be symmetric')
    graph = {mapping[c]: [mapping[n] for n in graph_by_name[c]] for c in camera_keys}
    return dict(camera_view_mapping=mapping, camera_prefix_mapping=prefix,
                cross_view_attn_map=graph, sha256=hashlib.sha256(raw).hexdigest(),
                configuration=value)


def dataset_rig_kwargs(rig):
    if rig is None:
        return {}
    return {key: rig[key] for key in ('camera_view_mapping', 'camera_prefix_mapping')}
