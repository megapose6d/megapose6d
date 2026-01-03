#!/usr/bin/env python3
"""
Test client for MegaPose ZMQ server.
Sends image + label, receives 6D pose.
"""

import argparse
import json
import numpy as np
import zmq
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test client for MegaPose ZMQ server."
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the image file",
    )
    parser.add_argument(
        "label",
        type=str,
        help="Object label (must match mesh filename in server's models/ dir)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Server host (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5556,
        help="Server port (default: 5556)",
    )
    parser.add_argument(
        "--fx", type=float, default=600.0, help="Camera focal length x"
    )
    parser.add_argument(
        "--fy", type=float, default=600.0, help="Camera focal length y"
    )
    parser.add_argument(
        "--cx", type=float, default=320.0, help="Camera principal point x"
    )
    parser.add_argument(
        "--cy", type=float, default=240.0, help="Camera principal point y"
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        help="Optional bounding box as 'x1,y1,x2,y2'",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return

    # Setup ZMQ
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    server_address = f"tcp://{args.host}:{args.port}"
    socket.connect(server_address)
    print(f"[INFO] Connected to {server_address}")

    # Prepare camera intrinsics
    camera_K = [
        [args.fx, 0, args.cx],
        [0, args.fy, args.cy],
        [0, 0, 1]
    ]

    # Prepare metadata
    metadata = {
        "label": args.label,
        "camera_K": camera_K,
    }
    
    # Add bbox if provided
    if args.bbox:
        bbox = [float(x) for x in args.bbox.split(",")]
        metadata["bbox"] = bbox

    # Read image
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    # Send request: [metadata, image]
    frames = [json.dumps(metadata).encode("utf-8"), image_bytes]
    
    print(f"[INFO] Sending request...")
    print(f"  - Image: {image_path.name} ({len(image_bytes)} bytes)")
    print(f"  - Label: {args.label}")
    socket.send_multipart(frames)

    # Receive response
    response_bytes = socket.recv()
    response = json.loads(response_bytes.decode("utf-8"))

    if "error" in response:
        print(f"[ERROR] Server error: {response['error']}")
    else:
        poses = response.get("poses", [])
        print(f"[INFO] Received {len(poses)} pose(s)")
        
        for i, pose in enumerate(poses):
            print(f"\n  Pose {i+1}:")
            print(f"    Label: {pose['label']}")
            print(f"    Quaternion (wxyz): {pose['quaternion']}")
            print(f"    Translation (xyz): {pose['translation']}")
            print(f"    Score: {pose.get('score', 'N/A')}")

    socket.close()
    context.term()


if __name__ == "__main__":
    main()
