# Annotation Importer

A command-line tool for importing video annotation data from LabelBox and extracting it into structured CSV format for machine learning workflows.

## Summary

This tool provides two main functionalities:

1. **Import annotations** from LabelBox projects via API and save them as JSON exports
2. **Extract and transform** JSON exports into structured CSV files with:
   - Data row information (IDs, S3 paths, dataset metadata)
   - Media attributes (frame counts)
   - Custom metadata fields (system IDs, event data, weights, face detection info)
   - Project classifications (food waste visibility, event actions, face masking, event types)
   - Frame-level bounding boxes and hard negative examples

The tool is designed for video annotation workflows where frame-level object detection and video-level classifications need to be extracted for training and evaluation.

## Installation

1. Create a virtual environment using `uv`:
```bash
uv venv
source .venv/bin/activate  # On Linux/macOS
# or
.venv\Scripts\activate     # On Windows
```

2. Install dependencies:
```bash
uv pip install -r requirements.txt
```

3. Create a `.env` file in the project directory with your LabelBox API key:
```bash
LABELBOX_API_KEY=your_api_key_here
```

You can reuse my api key if you haven't created your own.

## Usage

The tool provides two commands: `import-ds` (import from LabelBox) and `extract-ds` (convert JSON to CSV).

### Import annotations from LabelBox

```bash
python main.py import-ds --project-id <PROJECT_ID> --output-dir <OUTPUT_DIR> [--override]
```

**Arguments:**
- `--project-id`: LabelBox project ID to export
- `--output-dir`: Directory to save the exported JSON file
- `--override`: (Optional) Overwrite existing export file

**Output:** Creates `<PROJECT_ID>_export.json` in the output directory.

### Extract JSON to CSV

```bash
python main.py extract-ds --input-json <JSON_FILE> --output-csv <OUTPUT_PATH>
```

**Arguments:**
- `--input-json`: Path to the exported JSON file
- `--output-csv`: Output CSV file path or directory (if directory, uses input filename)

**Output:** CSV file with structured annotation data including metadata, classifications, and bounding boxes.

## Examples

### Import a single project

```bash
python main.py import-ds \
  --project-id cmbhxm0p50pix07ybfyj2elqw \
  --output-dir /data/labelbox \
  --override
```

### Extract annotations to CSV

```bash
python main.py extract-ds \
  --input-json /data/labelbox/cmbhxm0p50pix07ybfyj2elqw_export.json \
  --output-csv /data/labelbox/annotations.csv
```

### Batch processing with shell scripts

The repository includes helper scripts for processing multiple projects:

**Import multiple projects:**
```bash
./run_import_ds.sh
```

**Extract multiple exports to CSV:**
```bash
./run_extract_ds.sh
```

These scripts process a predefined list of project IDs. Edit the `PROJECT_IDS` array in each script to customize the projects to process.

### Custom Python binary

Both scripts support custom Python interpreters via the `PYTHON_BIN` environment variable:

```bash
PYTHON_BIN=/path/to/python3.9 ./run_import_ds.sh
```

## CSV Output Schema

The extracted CSV contains the following columns:

- **data_row/***: Row IDs, global keys, S3 paths, dataset IDs, timestamps
- **media_attributes/frame_count**: Number of frames in the video
- **metadata_fields/***: Custom fields like systemId, eventUuid, startTime, endTime, type, weightDelta, grossWeight, numFaces, avgConfidence
- **projects/name**: Project name
- **projects/classifications/***: FOOD_WASTE_VISIBILITY, EVENT_ACTION_COMMENCING, FACE_IDENTITY_MASKED, EVENT_TYPE
- **frames/bounding_box**: JSON array of bounding boxes with frame numbers and coordinates
- **frames/hard_negative**: JSON array of frame numbers marked as hard negatives
