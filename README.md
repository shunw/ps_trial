# People Cutter

This project provides a Python script to automatically detect people in images and cut them out, removing the background. It uses the `ultralytics` YOLOv8 segmentation model (`yolov8n-seg.pt`) to generate precise masks for each person.

## Features

*   **Automatic Detection:** Detects all people in an image.
*   **Background Removal:** Uses instance segmentation to remove the background, leaving only the person.
*   **Transparent Output:** Saves each detected person as a separate PNG file with a transparent background (BGRA).
*   **CLI Interface:** Easy-to-use command-line interface.

## Prerequisites

*   **Python 3.8+**
*   **uv**: A fast Python package installer and resolver.

## Installation

This project uses `uv` for dependency management. You don't need to manually create a virtual environment or install packages if you run the script using `uv`.

1.  **Install `uv`** (if not already installed):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2.  **Clone the repository** (or navigate to the project folder).

## Usage

You can run the script directly using `uv`. It will automatically handle dependencies (`ultralytics`, `opencv-python`, `numpy`).

### Basic Usage

To process an image and save the cut-outs to a default `results` folder (located next to the input image):

```bash
uv run src/people_cutter.py path/to/your/image.jpg
```

### Specify Output Directory

To save the cut-outs to a specific directory:

```bash
uv run src/people_cutter.py path/to/your/image.jpg -o /path/to/output/folder
```

### Example

```bash
# Process 'resources/sample.jpg' and save results to 'output/'
uv run src/people_cutter.py resources/sample.jpg -o output
```

This will generate files like `sample_person_1.png`, `sample_person_2.png`, etc., in the `output/` directory.

## Testing

The project includes unit tests to verify the functionality. You can run them using `uv`:

```bash
uv run --with ultralytics --with opencv-python --with numpy python -m unittest discover -s tests
```

## Project Structure

*   `src/`: Contains the source code (`people_cutter.py`).
*   `tests/`: Contains the unit tests (`test_people_cutter.py`).
*   `resources/`: Directory to store input images.

## Dependencies

*   `ultralytics`: For YOLOv8 object detection and segmentation.
*   `opencv-python`: For image processing (reading, writing, resizing).
*   `numpy`: For numerical operations on image arrays.