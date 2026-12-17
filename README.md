# Door detection in single photographs

**Moriyah Schick** · Computer Vision · GC 74030-1 · Final project

This project explores the use of edge detection and geometric properties to identify doors in two-dimensional color photographs. The Canny edge detection algorithm is implemented in Python using NumPy and SciPy. Each stage of the algorithm is implemented individually, including Gaussian smoothing, Sobel gradient calculation, non-maximum suppression, double thresholding, and edge tracking by hysteresis. It then uses OpenCV to find and simplify contours. The final image shows every qualifying four-sided outline in yellow. A scene can produce zero, one, or several candidates.


## Requirements

- Python 3 (tested with Python 3.11.6)
- NumPy
- SciPy
- Matplotlib
- OpenCV

## Installation

From the root directory of the repository, create and activate a virtual
environment and install the required dependencies.

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

When opening a new terminal session, activate the existing virtual environment before running the program.

## Usage

Three example photographs are included in the `images/` directory. To process another photograph, replace the example path with the path to an RGB JPEG image.

### Display the detected doors

```bash
python main.py --image images/door1.jpg
```

### Display the complete detection pipeline

```bash
python main.py --image images/door1.jpg --visualize
```

The visualization displays nine labeled images in a 3x3 grid showing the intermediate processing stages and final detection result.

### Save the detection result

```bash
python main.py --image images/door1.jpg --output outputs/door1.png
```

### Display the pipeline and save the detection result

```bash
python main.py --image images/door1.jpg --visualize --output outputs/door1.png
```

When an output path is supplied, missing parent directories are created automatically, and existing output files are overwritten.

To view all available command-line options, run:

```bash
python main.py --help
```

## Repository guide

| Path | Purpose |
| --- | --- |
| [main.py](main.py) | Command-line argument handling, image display, and file output |
| [src/edge_detection.py](src/edge_detection.py) | Grayscale conversion and custom implementation of the five stages of Canny edge detection |
| [src/door_detection.py](src/door_detection.py) | Contour extraction, polygon approximation, geometric filtering, and door identification |
| [src/visualization.py](src/visualization.py) | Visualization of intermediate processing stages and final detection results in a 3x3 grid |
| [images/](images/) | Three example input photographs |
| [requirements.txt](requirements.txt) | Python package dependencies and version requirements |


## Results and limitations

The yellow outline follows the visible door in each of the three saved examples. These are qualitative demonstrations, and do not establish performance on unseen scenes or the false-positive rate on images without doors.

## Example output

Running the following command displays the complete door detection pipeline, from the original photograph through each stage of Canny edge detection to the final detected door.

```bash
python main.py --image images/door2.jpg --visualize
```

Filtered contours are shown in magenta, and the detected door is outlined in yellow.

![Door detection pipeline](images/door2-pipeline.png)

## Reference

Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 8(6), 679–698.
