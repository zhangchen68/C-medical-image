# Run this file inside the 3D Slicer Python console.
# It exports T1ce axial slices and binary whole-tumor masks for a C++/LibTorch trainer.

import os
import random
import numpy as np
import slicer
import vtk
from vtk.util.numpy_support import numpy_to_vtk


INPUT_DIR = r"D:\paper_code_test\SegMamba-V2-main\brats23\data\raw_data\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
OUTPUT_DIR = r"D:\CppMedicalImageSegmentation\data2d"
NEGATIVE_SLICES_PER_CASE = 10
SEED = 42


def patient_key(case_name):
    # Group longitudinal visits from the same patient before train/validation/test split.
    return "-".join(case_name.split("-")[:3])


def write_png(path, image_array):
    array = np.ascontiguousarray(image_array, dtype=np.uint8)
    image_data = vtk.vtkImageData()
    image_data.SetDimensions(int(array.shape[1]), int(array.shape[0]), 1)
    vtk_array = numpy_to_vtk(array.reshape(-1), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    image_data.GetPointData().SetScalars(vtk_array)
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(path)
    writer.SetInputData(image_data)
    writer.Write()
    if writer.GetErrorCode() != vtk.VTK_OK:
        raise RuntimeError("PNG write failed: " + path)


def make_split_map(case_names):
    patients = sorted({patient_key(name) for name in case_names})
    rng = random.Random(SEED)
    rng.shuffle(patients)
    train_end = int(len(patients) * 0.80)
    val_end = train_end + int(len(patients) * 0.10)
    train_patients = set(patients[:train_end])
    val_patients = set(patients[train_end:val_end])
    split_map = {}
    for name in case_names:
        key = patient_key(name)
        if key in train_patients:
            split_map[name] = "train"
        elif key in val_patients:
            split_map[name] = "val"
        else:
            split_map[name] = "test"
    return split_map


def main():
    if not os.path.isdir(INPUT_DIR):
        raise RuntimeError("Training data folder not found: " + INPUT_DIR)

    case_names = []
    case_paths = {}
    for name in sorted(os.listdir(INPUT_DIR)):
        case_dir = os.path.join(INPUT_DIR, name)
        if not os.path.isdir(case_dir):
            continue
        image_candidates = [
            os.path.join(case_dir, name + "-t1c.nii.gz"),
            os.path.join(case_dir, "t1c.nii.gz"),
        ]
        label_candidates = [
            os.path.join(case_dir, name + "-seg.nii.gz"),
            os.path.join(case_dir, "seg.nii.gz"),
        ]
        image_path = next((path for path in image_candidates if os.path.isfile(path)), None)
        label_path = next((path for path in label_candidates if os.path.isfile(path)), None)
        if image_path and label_path:
            case_names.append(name)
            case_paths[name] = (image_path, label_path)

    if not case_names:
        raise RuntimeError(
            "No BraTS cases found. Expected t1c.nii.gz and seg.nii.gz "
            "inside each case folder (optionally prefixed by the case name)."
        )

    split_map = make_split_map(case_names)
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(OUTPUT_DIR, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, split, "masks"), exist_ok=True)

    rng = random.Random(SEED)
    exported = {"train": 0, "val": 0, "test": 0}
    skipped = []

    for case_index, case_name in enumerate(case_names, start=1):
        image_path, label_path = case_paths[case_name]
        image_node = None
        label_node = None
        try:
            image_node = slicer.util.loadVolume(image_path, {"show": False})
            label_node = slicer.util.loadVolume(label_path, {"labelmap": True, "show": False})
            image_volume = np.array(slicer.util.arrayFromVolume(image_node), dtype=np.float32, copy=True)
            label_volume = np.array(slicer.util.arrayFromVolume(label_node), copy=True)

            if image_volume.ndim != 3 or label_volume.ndim != 3 or image_volume.shape != label_volume.shape:
                raise RuntimeError("t1c and seg array dimensions do not match")

            nonzero_values = image_volume[image_volume > 0]
            if nonzero_values.size == 0:
                raise RuntimeError("T1ce volume contains no nonzero voxels")
            low, high = np.percentile(nonzero_values, [1.0, 99.0])
            if high <= low:
                high = low + 1.0
            image_volume = np.clip((image_volume - low) / (high - low), 0.0, 1.0)
            image_volume = (image_volume * 255.0).astype(np.uint8)
            binary_volume = (label_volume > 0).astype(np.uint8) * 255

            positive_slices = np.flatnonzero(np.any(binary_volume > 0, axis=(1, 2))).tolist()
            negative_slices = np.flatnonzero(~np.any(binary_volume > 0, axis=(1, 2))).tolist()
            rng.shuffle(negative_slices)
            selected_slices = sorted(set(positive_slices + negative_slices[:NEGATIVE_SLICES_PER_CASE]))

            split = split_map[case_name]
            image_output_dir = os.path.join(OUTPUT_DIR, split, "images")
            mask_output_dir = os.path.join(OUTPUT_DIR, split, "masks")
            for slice_index in selected_slices:
                stem = "{}_{:03d}.png".format(case_name, slice_index)
                write_png(os.path.join(image_output_dir, stem), image_volume[slice_index])
                write_png(os.path.join(mask_output_dir, stem), binary_volume[slice_index])
                exported[split] += 1

            if case_index % 10 == 0 or case_index == len(case_names):
                print("[{}/{}] {} -> {} ({} slices)".format(
                    case_index, len(case_names), case_name, split, len(selected_slices)))
                slicer.app.processEvents()
        except Exception as error:
            skipped.append((case_name, str(error)))
            print("Skipped {}: {}".format(case_name, error))
        finally:
            if label_node is not None:
                slicer.mrmlScene.RemoveNode(label_node)
            if image_node is not None:
                slicer.mrmlScene.RemoveNode(image_node)
            slicer.app.processEvents()

    print("Export complete. Slice counts: {}".format(exported))
    print("Skipped cases: {}".format(len(skipped)))
    print("Output folder: " + OUTPUT_DIR)
    if skipped:
        print("First skipped cases: {}".format(skipped[:10]))


main()
