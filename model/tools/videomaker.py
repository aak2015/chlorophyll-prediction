from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
import os

image_folders = ["./data/output/figures/post-gapfill", "./data/output/figures/pre-gapfill"]

for folder in image_folders:
    image_files = [os.path.join(folder, img) for img in os.listdir(folder)]
    image_files.sort()
    clip = ImageSequenceClip(image_files, fps = 1)
    clip.write_videofile(f"./data/output/videos/{folder.split('/')[-1]}.mp4", codec = "libx264")
