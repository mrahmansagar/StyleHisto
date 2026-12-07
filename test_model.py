import os
import numpy as np
import argparse
from keras.models import load_model
from tfgans import utils
from src.dataloader import pad_image_to_patch_size
import tifffile
from patchify import patchify, unpatchify
from natsort import natsorted
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="CLI tool to test trained generator using tfgans. The test image folder can be a list of full images or list of patches",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
                "Example usage:\n"
                "python3 test_model.py --src_dir path/to/ct_images "
                "--model_path ./trained_model.h5 "
                "--output_dir ./test_output --mode full"
        )
    )
    # Directory paths
    parser.add_argument("--src_dir", 
                        type=str, 
                        required=True, 
                        help="Directory containing test source images")

    parser.add_argument("--model_path", 
                        type=str, 
                        required=True, 
                        help="Path to the trained Pix2Pix model (.h5 file)")

    parser.add_argument("--output_dir", 
                        type=str, 
                        required=True, 
                        help="Directory to save the generated images")

    parser.add_argument("--mode", 
                        choices=["patch", "full"],
                        default="full",
                        help="Type of source images, if the directory contains patches then change to patch mode")

    return parser.parse_args()


def get_output_path(output_dir, file_name):
    base, ext = os.path.splitext(file_name)
    path = os.path.join(output_dir, file_name)

    if os.path.exists(path):
        counter = 1
        while True:
            candidate = os.path.join(output_dir, f"{base}_{counter}{ext}")
            if not os.path.exists(candidate):
                print(
                    f"Warning: file with same name already exists. "
                    f"Saving as {os.path.basename(candidate)}"
                )
                return candidate
            counter += 1

    return path

def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    model = load_model(args.model_path, compile=False)
    patch_h, patch_w, channel = model.input_shape[1:]


    color_mode = "rgb"
    if channel == 1:
        color_mode = "grayscale"

    if args.mode == "patch":
        src_patches = utils.load_images_in_shape(args.src_dir, color_mode=color_mode, 
                                              target_size=(model.input_shape[1], model.input_shape[2]))
        
        patch_names = natsorted(os.listdir(args.src_dir))
        
        if len(src_patches) != len(patch_names):
            raise ValueError("Number of loaded images does not match the number of source filenames.")
                

        
        scaled_src_patches = utils.scale_data(src_patches)
        gen_patches = model.predict(scaled_src_patches)
        gen_patches = (gen_patches + 1) / 2.0
        gen_patches = np.clip(gen_patches, 0, 1)

        for a_patch, name in tqdm(zip(gen_patches, patch_names),  total=len(patch_names), desc="Generating patches"):
            file_name, _ = os.path.splitext(name)
            file_name_we = f"gen_{file_name}.tif"
            tifffile.imwrite(get_output_path(args.output_dir, file_name_we), np.rint(a_patch*255).astype(np.uint8))
            # tifffile.imwrite(os.path.join(args.output_dir, file_name_we), np.rint(a_patch*255).astype(np.uint8))


    if args.mode == "full":
        src_data = utils.load_images_in_shape(args.src_dir, color_mode=color_mode)
        img_names = natsorted(os.listdir(args.src_dir))
        
        if len(src_data) != len(img_names):
                    raise ValueError("Number of loaded images does not match the number of source filenames.")
        
        for full_img, name in tqdm(zip(src_data, img_names), total=len(img_names), desc="Generating images"):
            # original shape
            original_h, original_w = full_img.shape[:2]
            # padding for multiple of patch size
            padded_full_img = pad_image_to_patch_size(full_img, patch_size=patch_h)
            # split into patches 
            src_patches = patchify(padded_full_img, patch_size=model.input_shape[1:], step=model.input_shape[1:])
            # saving the original grid space
            grid_shape = src_patches.shape[:3]
            # reshaping as input shape of the model
            src_patches_in_shape = src_patches.reshape(-1, patch_h, patch_w, channel)
            # model prediction
            gen_patches = model.predict(utils.scale_data(src_patches_in_shape))
            # scaling the data to [0 1]
            gen_patches = (gen_patches + 1) / 2.0
            gen_patches = np.clip(gen_patches, 0, 1)
            # reshaping for unpatchifying 
            gen_patches = gen_patches.reshape(*grid_shape, *gen_patches.shape[1:])
            # Reconstruct padded generated image
            padded_gen_img = unpatchify(gen_patches, (*padded_full_img.shape[:2], gen_patches.shape[-1]))
            # Remove padding
            gen_img = padded_gen_img[:original_h, :original_w, :]

            file_name, _ = os.path.splitext(name)
            file_name_we = f"gen_{file_name}.tif"
            tifffile.imwrite(get_output_path(args.output_dir, file_name_we), np.rint(gen_img*255).astype(np.uint8))
            # tifffile.imwrite(os.path.join(args.output_dir, file_name_we), np.rint(gen_img*255).astype(np.uint8))


if __name__ == "__main__":
    main()




