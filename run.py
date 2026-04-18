import argparse
import csv
import os
import subprocess

import cv2
import tensorflow as tf


def setup_cpu():
    print("⚠️ GPU check skipped — using CPU", flush=True)


def load_model(model_path):
    print(f"Loading model from {model_path} on CPU...", flush=True)
    with tf.device("/CPU:0"):
        model = tf.saved_model.load(model_path)
    return model


def draw_skeletons(frame, poses2d, edges, w, h):
    if poses2d is None:
        return

    for pose in poses2d:
        pts = pose.astype(int)

        for i, j in edges:
            if i < len(pts) and j < len(pts):
                x1, y1 = pts[i]
                x2, y2 = pts[j]

                if (
                    0 <= x1 < w and 0 <= y1 < h
                    and 0 <= x2 < w and 0 <= y2 < h
                ):
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)

        for x, y in pts:
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(frame, (x, y), 2, (0, 128, 255), -1)


def write_csv_header(csv_writer):
    csv_writer.writerow(["frame", "person_id", "joint_id", "x", "y", "z"])


def write_pose3d_rows(csv_writer, frame_number, poses3d):
    if poses3d is None:
        return

    for person_id, pose in enumerate(poses3d):
        for joint_id, joint in enumerate(pose):
            x, y, z = joint
            csv_writer.writerow([
                frame_number,
                person_id,
                joint_id,
                float(x),
                float(y),
                float(z),
            ])


def process_video(
    input_path,
    temp_output_path,
    csv_output_path,
    model,
    skeleton,
    resize_factor=0.25,
    frame_skip=2,
):
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_w = int(width * resize_factor)
    out_h = int(height * resize_factor)

    out_fps = fps / frame_skip if frame_skip > 0 else fps
    if out_fps <= 0:
        out_fps = fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_output_path, fourcc, out_fps, (out_w, out_h))

    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video for writing: {temp_output_path}")

    edges = model.per_skeleton_joint_edges[skeleton].numpy().tolist()

    source_frame_idx = 0
    processed_count = 0

    with open(csv_output_path, "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        write_csv_header(csv_writer)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            source_frame_idx += 1

            if frame_skip > 1 and source_frame_idx % frame_skip != 0:
                continue

            processed_count += 1

            frame_small = cv2.resize(frame, (out_w, out_h))
            rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)

            with tf.device("/CPU:0"):
                image_tensor = tf.convert_to_tensor(rgb)
                pred = model.detect_poses(image_tensor, skeleton=skeleton)

            poses2d = pred.get("poses2d", None)
            poses3d = pred.get("poses3d", None)

            if poses2d is not None and hasattr(poses2d, "numpy"):
                poses2d = poses2d.numpy()

            if poses3d is not None and hasattr(poses3d, "numpy"):
                poses3d = poses3d.numpy()

            write_pose3d_rows(csv_writer, processed_count, poses3d)

            draw_skeletons(frame_small, poses2d, edges, out_w, out_h)
            out.write(frame_small)

            if processed_count % 25 == 0:
                print(f"Processed {processed_count} frames", flush=True)

    cap.release()
    out.release()

    print(f"🎬 Temp video saved: {temp_output_path}", flush=True)
    print(f"📄 CSV saved: {csv_output_path}", flush=True)


def compress_video(input_path, output_path):
    print("📦 Compressing video...", flush=True)

    subprocess.run(
        [
            "ffmpeg",
            "-i",
            input_path,
            "-vcodec",
            "libx264",
            "-crf",
            "30",
            "-preset",
            "fast",
            "-y",
            output_path,
        ],
        check=True,
    )

    print(f"✅ Compressed video saved: {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--skeleton", default="smpl_24")

    args = parser.parse_args()

    setup_cpu()
    model = load_model(args.model)

    output_dir = os.path.dirname(args.out)
    os.makedirs(output_dir, exist_ok=True)

    csv_dir = os.path.dirname(args.csv)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    temp_output = os.path.join(output_dir, "temp_output.mp4")

    process_video(
        input_path=args.video,
        temp_output_path=temp_output,
        csv_output_path=args.csv,
        model=model,
        skeleton=args.skeleton,
        resize_factor=0.25,
        frame_skip=2,
    )

    compress_video(temp_output, args.out)

    if os.path.exists(temp_output):
        os.remove(temp_output)
        print("🗑️ Temp file deleted", flush=True)


if __name__ == "__main__":
    main()
    