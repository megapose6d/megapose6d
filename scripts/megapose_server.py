#!/usr/bin/env python3
"""
ZMQ server for MegaPose 6D pose estimation.
Receives image + object label (bbox optional), returns 6D poses.
Mesh'ler local models/ klasöründen yüklenir.
"""

import argparse
import io
import json
import numpy as np
import pandas as pd
import torch
import zmq
from pathlib import Path
from PIL import Image

# MegaPose imports
from megapose.inference.types import ObservationTensor, DetectionsType
from megapose.utils.load_model import load_named_model
from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
from megapose.lib3d.transform import Transform
from megapose.utils.tensor_collection import PandasTensorCollection

# Default models directory
MODELS_DIR = Path(__file__).parent.parent / "models"


def parse_args():
    parser = argparse.ArgumentParser(
        description="ZMQ server for MegaPose 6D pose estimation."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="megapose-1.0-RGB-multi-hypothesis",
        help="Model name (default: megapose-1.0-RGB-multi-hypothesis)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5556,
        help="ZMQ port to bind to (default: 5556)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="*",
        help="Host to bind to (default: * for all interfaces)",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(MODELS_DIR),
        help=f"Directory containing mesh files (default: {MODELS_DIR})",
    )
    return parser.parse_args()


def load_megapose_model(model_name: str, device: torch.device):
    """Load MegaPose model."""
    print(f"[INFO] Loading model: {model_name}")
    model = load_named_model(model_name, device)
    print(f"[INFO] Model loaded successfully")
    return model


def discover_meshes(models_dir: Path) -> dict:
    """
    Discover available mesh files in models directory.
    Returns dict: {label: mesh_path}
    """
    meshes = {}
    extensions = [".obj", ".ply", ".stl", ".glb", ".gltf"]
    
    if not models_dir.exists():
        print(f"[WARNING] Models directory not found: {models_dir}")
        return meshes
    
    for ext in extensions:
        for mesh_path in models_dir.glob(f"*{ext}"):
            label = mesh_path.stem
            meshes[label] = mesh_path
            
        # Also check subdirectories
        for subdir in models_dir.iterdir():
            if subdir.is_dir():
                for mesh_path in subdir.glob(f"*{ext}"):
                    label = subdir.name
                    meshes[label] = mesh_path
                    break
    
    return meshes


def create_object_dataset(mesh_path: Path, label: str) -> RigidObjectDataset:
    """Create object dataset from a single mesh file."""
    rigid_object = RigidObject(
        label=label,
        mesh_path=mesh_path,
        mesh_units="m",
    )
    return RigidObjectDataset(objects=[rigid_object])


def create_detections(label: str, bbox: list, device: torch.device) -> DetectionsType:
    """
    Create DetectionsType from label and bbox.
    
    Args:
        label: Object label
        bbox: [x1, y1, x2, y2] bounding box
        device: torch device
    
    Returns:
        DetectionsType (PandasTensorCollection)
    """
    df = pd.DataFrame([{
        "label": label,
        "batch_im_id": 0,
        "instance_id": 0,
        "score": 1.0,
    }])
    
    bboxes = torch.tensor([bbox], dtype=torch.float32, device=device)
    
    return PandasTensorCollection(df, bboxes=bboxes)


def process_request(
    model,
    image_bytes: bytes,
    label: str,
    mesh_path: Path,
    camera_K: np.ndarray,
    bbox: list = None,
    device: torch.device = None,
) -> dict:
    """
    Process a pose estimation request.
    
    Args:
        model: MegaPose model
        image_bytes: RGB image bytes
        label: Object label
        mesh_path: Path to mesh file
        camera_K: 3x3 camera intrinsic matrix
        bbox: Optional [x1, y1, x2, y2] bounding box
        device: torch device
    
    Returns:
        Dictionary with poses
    """
    # Decode image
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
    image_np = np.array(image)
    
    # Create object dataset
    object_dataset = create_object_dataset(mesh_path, label)
    
    # Create observation tensor
    observation = ObservationTensor.from_numpy(
        rgb=image_np,
        depth=None,
        K=camera_K,
    ).cuda()
    
    # Create detections if bbox provided
    detections = None
    run_detector = True
    
    if bbox is not None:
        detections = create_detections(label, bbox, device)
        run_detector = False
        print(f"[INFO] Using provided bbox: {bbox}")
    else:
        print(f"[INFO] No bbox provided, running detector")
    
    # Run inference
    with torch.no_grad():
        output, extra_data = model.run_inference_pipeline(
            observation=observation,
            detections=detections,
            run_detector=run_detector,
            n_refiner_iterations=5,
            n_pose_hypotheses=1,
        )
    
    # Extract poses
    poses = []
    if output is not None and len(output) > 0:
        for i in range(len(output)):
            pose_tensor = output.poses[i]  # [4,4] transformation matrix
            T = pose_tensor.cpu().numpy()
            translation = T[:3, 3].tolist()
            
            from scipy.spatial.transform import Rotation
            rotation = Rotation.from_matrix(T[:3, :3])
            quaternion = rotation.as_quat().tolist()  # [x, y, z, w]
            quaternion = [quaternion[3], quaternion[0], quaternion[1], quaternion[2]]  # [w, x, y, z]
            
            # Get score if available
            score = 1.0
            if hasattr(output, 'infos') and 'pose_score' in output.infos.columns:
                score = float(output.infos.iloc[i]['pose_score'])
            
            poses.append({
                "label": label,
                "quaternion": quaternion,
                "translation": translation,
                "score": score,
            })
    
    return {"poses": poses, "timing": extra_data.get("timing_str", "")}


def serialize_response(response: dict) -> bytes:
    return json.dumps(response).encode("utf-8")


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)

    # Discover available meshes
    meshes = discover_meshes(models_dir)
    print(f"[INFO] Found {len(meshes)} mesh(es) in {models_dir}:")
    for label, path in meshes.items():
        print(f"  - {label}: {path.name}")
    
    if not meshes:
        print(f"[WARNING] No meshes found! Add .obj/.ply/.stl files to {models_dir}")

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # Load model
    model = load_megapose_model(args.model, device)

    # Setup ZMQ
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    bind_address = f"tcp://{args.host}:{args.port}"
    socket.bind(bind_address)
    print(f"[INFO] ZMQ server listening on {bind_address}")
    print("[INFO] Ready to receive requests...")
    print("[INFO] Protocol: [metadata_json, image_bytes]")
    print("[INFO] metadata: {label, camera_K, bbox? (optional)}")

    try:
        while True:
            frames = socket.recv_multipart()
            
            if len(frames) < 2:
                socket.send(serialize_response({"error": "Invalid request: need [metadata, image]"}))
                continue
            
            metadata = json.loads(frames[0].decode("utf-8"))
            image_bytes = frames[1]
            
            label = metadata.get("label")
            bbox = metadata.get("bbox")  # Optional [x1, y1, x2, y2]
            
            bbox_str = f", bbox: {bbox}" if bbox else ", no bbox (using detector)"
            print(f"[INFO] Request - label: {label}{bbox_str}, image: {len(image_bytes)} bytes")

            try:
                if not label:
                    raise ValueError("Missing 'label' in metadata")
                
                if label not in meshes:
                    available = list(meshes.keys())
                    raise ValueError(f"Unknown label '{label}'. Available: {available}")
                
                mesh_path = meshes[label]
                camera_K = np.array(metadata["camera_K"])
                
                result = process_request(
                    model=model,
                    image_bytes=image_bytes,
                    label=label,
                    mesh_path=mesh_path,
                    camera_K=camera_K,
                    bbox=bbox,
                    device=device,
                )
                
                print(f"[INFO] Found {len(result['poses'])} poses. {result.get('timing', '')}")
                socket.send(serialize_response(result))

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                print(f"[ERROR] {error_msg}")
                import traceback
                traceback.print_exc()
                socket.send(serialize_response({"error": error_msg}))

    except KeyboardInterrupt:
        print("\n[INFO] Shutting down server...")
    finally:
        socket.close()
        context.term()


if __name__ == "__main__":
    main()
