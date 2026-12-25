# 🖼️ The images

The 50 images in `test/` are real fluorescence microscopy images of cell nuclei with human
annotations. They come from image set **BBBC038v1** (Kaggle 2018 Data Science Bowl), available
from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC038), and
are published under **CC0**, so anyone may use them.

- **Selection:** the fluorescence subset that the [StarDist](https://github.com/stardist/stardist)
  authors prepared, with their split into 447 training and 50 test images.
- **Changed here:** only the file compression. The pixels are identical.
- **Training images:** not stored here. `python -c "from vvlab.data import download; download()"`
  fetches them and compares the checksum.
- **People:** the files hold cell images only, with no names or patient details.

Citation: Caicedo, J. C. et al., *Nucleus segmentation across imaging experiments: the 2018 Data
Science Bowl*, Nature Methods 16, 1247 to 1253 (2019).
