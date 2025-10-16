import labelbox as lb
from dotenv import load_dotenv
import glob, os, json, boto3, argparse
import pandas as pd
from tqdm import tqdm
import typing as T 


# Stream the export using a callback function
def json_stream_handler(output: lb.BufferedJsonConverterOutput):
    print(output.json)


def import_dataset(args):
    
    print(f"[INFO] Task ID: {args.project_id}")
    print(f"[INFO] Output directory: {args.output_dir}")
    print(f"[INFO] Override: {args.override}")

    # Load environment variables from .env file
    print("[INFO] Loading environment variables from .env file...")
    load_dotenv()
    
    # Get lb.API key from environment variable
    api_key = os.getenv('LABELBOX_API_KEY')
    if not api_key:
        raise ValueError("LABELBOX_API_KEY not found in environment variables")
    print("[INFO] LABELBOX_API_KEY loaded successfully.")

    client = lb.Client(api_key=api_key)
    print("[INFO] Connected to LabelBox API.")

    # Follow simple export flow: empty params, wait, check errors, get result JSON
    params = {
        "data_row_details": True,
        "metadata_fields": True
    }
    project = client.get_project(args.project_id)
    export_task = project.export(params=params)

    print("[INFO] Waiting for export task to complete...")
    export_task.wait_till_done()
    try:
        errs = getattr(export_task, 'errors', None)
        if errs:
            print("[ERROR] Export task completed with errors:")
            print(errs)
    except Exception:
        # Try streamable errors if provided by SDK
        stream_errs = None
        if hasattr(export_task, 'get_streamable_errors'):
            try:
                stream_errs = export_task.get_streamable_errors()
            except Exception:
                stream_errs = None
        elif hasattr(export_task, 'streamable_errors'):
            try:
                stream_errs = export_task.streamable_errors
            except Exception:
                stream_errs = None
        if stream_errs:
            print("[ERROR] Export task reported streamable errors:")
            print(stream_errs)
    # Obtain export payload: some export versions return a summary in `result`.
    # If so, fallback to the buffered stream to collect actual rows.
    export_json = export_task.result
    try:
        # If result is a JSON string, attempt to parse
        if isinstance(export_json, str):
            parsed = json.loads(export_json)
        else:
            parsed = export_json

        needs_stream = False
        if isinstance(parsed, dict):
            # Looks like a summary payload (e.g., {"result": {...}, "errors": {...}})
            if 'result' in parsed and 'errors' in parsed and 'data_row' not in parsed:
                needs_stream = True
        elif not isinstance(parsed, list):
            needs_stream = True

        if needs_stream and hasattr(export_task, 'get_buffered_stream'):
            export_json = [row.json for row in export_task.get_buffered_stream()]
        else:
            export_json = parsed
    except Exception:
        # As a last resort, try the buffered stream
        if hasattr(export_task, 'get_buffered_stream'):
            export_json = [row.json for row in export_task.get_buffered_stream()]

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{args.project_id}_export.json")
    if os.path.exists(output_path) and not args.override:
        print(f"[WARNING] Output file {output_path} already exists. Use --override to overwrite.")
        print("[INFO] Skipping export.")
        return

    with open(output_path, 'w') as f:
        json.dump(export_json, f, indent=2)
    try:
        count = len(export_json)
    except TypeError:
        count = 1 if export_json else 0
    print(f"[INFO] Export complete. Saved {count} records to {output_path}.")


def extract_dataset(json_file_path: str) -> pd.DataFrame:
    """
    Extracts relevant information from a JSON file (based on a specific schema)
    and converts it into a Pandas DataFrame suitable for machine learning tasks.

    Args:
        json_file_path: Path to the input JSON file.

    Returns:
        A Pandas DataFrame containing the extracted data.
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found at {json_file_path}")
        return pd.DataFrame()
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {json_file_path}")
        return pd.DataFrame()
    except Exception as e:
        print(f"An unexpected error occurred while reading the file: {e}")
        return pd.DataFrame()

    # Normalize export formats: the export may be a list of dicts, a list of JSON strings, a JSONL string,
    # or a dict that wraps the list under common keys (e.g., 'data', 'result', 'items').
    if isinstance(data, str):
        # Treat as JSONL string
        lines = [ln for ln in data.splitlines() if ln.strip()]
        try:
            data = [json.loads(ln) for ln in lines]
        except Exception:
            pass
    if isinstance(data, dict):
        for key in ("data", "result", "items", "rows"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
    if isinstance(data, list) and data and isinstance(data[0], str):
        # Treat as list of JSON strings
        try:
            data = [json.loads(ln) for ln in data]
        except Exception:
            print("Error: Failed to parse list of JSON strings in export file")
            return pd.DataFrame()

    if not isinstance(data, list):
        print("[WARN] Export content did not parse into a list. Nothing to extract.")
        return pd.DataFrame()

    print(f"[INFO] Parsed {len(data)} records from export.")

    all_rows_data = []

    # Define the metadata schema names and classification values to extract,
    # based on the user's example.
    TARGET_METADATA_SCHEMAS = [
        "systemId", "eventUuid", "startTime", "endTime", "type",
        "typeSource", "weightDelta", "grossWeight", "numFaces", "avgConfidence"
    ]
    TARGET_CLASSIFICATION_VALUES = [
        "FOOD_WASTE_VISIBILITY", "EVENT_ACTION_COMMENCING",
        "FACE_IDENTITY_MASKED", "EVENT_TYPE"
    ]

    for record_index, record in enumerate(data):
        row_dict = {}

        # 1. data_row fields (support snake_case and camelCase)
        data_row = record.get('data_row') or record.get('dataRow') or {}
        row_dict['data_row/id'] = data_row.get('id')
        row_dict['data_row/global_key'] = data_row.get('global_key') or data_row.get('globalKey')
        row_dict['data_row/row_data'] = data_row.get('row_data') or data_row.get('rowData')

        # 2. data_row.details fields
        details = data_row.get('details', {}) or data_row.get('details') or {}
        row_dict['data_row/details/dataset_id'] = details.get('dataset_id') or details.get('datasetId')
        row_dict['data_row/details/updated_at'] = details.get('updated_at') or details.get('updatedAt')

        # 3. media_attributes fields
        media_attributes = record.get('media_attributes', {}) or record.get('mediaAttributes', {})
        row_dict['media_attributes/frame_count'] = media_attributes.get('frame_count') or media_attributes.get('frameCount')

        # 4. metadata_fields
        metadata_fields = record.get('metadata_fields', []) or record.get('metadataFields', [])
        metadata_map = {mf.get('schema_name') or mf.get('schemaName'): mf.get('value') 
                        for mf in metadata_fields if mf.get('schema_name')}
        for schema_name in TARGET_METADATA_SCHEMAS:
            row_dict[f'metadata_fields/{schema_name}'] = metadata_map.get(schema_name)

        # 5. projects and classifications
        projects_data = record.get('projects', {})
        project_name_found = False
        classifications_found = False

        if projects_data:
            first_project_key = next(iter(projects_data), None)
            if first_project_key:
                project_content = projects_data[first_project_key]
                row_dict['projects/name'] = project_content.get('name')
                project_name_found = True

                labels = project_content.get('labels', [])
                if labels and isinstance(labels, list) and len(labels) > 0:
                    annotations = labels[0].get('annotations', {})
                    
                    # --- Frame-level Extraction (Bounding boxes and Hard negatives) ---
                    frames_data = annotations.get('frames', {})
                    bounding_boxes = []
                    hard_negative_frames = []
                    if frames_data:
                        for frame_number, frame_content in frames_data.items():
                            # Objects -> bounding boxes
                            objects = frame_content.get('objects', {})
                            for _, obj_value in objects.items():
                                if 'bounding_box' in obj_value and obj_value['bounding_box']:
                                    bbox_data = obj_value['bounding_box']
                                    bounding_boxes.append({
                                        "frame": int(frame_number),
                                        "bounding_box": {
                                            "top": int(bbox_data.get('top', 0)),
                                            "left": int(bbox_data.get('left', 0)),
                                            "height": int(bbox_data.get('height', 0)),
                                            "width": int(bbox_data.get('width', 0))
                                        }
                                    })

                            # Classifications -> frame-level hard negatives
                            cls_list = frame_content.get('classifications', [])
                            for cf in cls_list:
                                if cf.get('value') == 'HARD_NEGATIVE_EXAMPLE':
                                    ans_val = None
                                    if cf.get('radio_answer'):
                                        ans_val = cf['radio_answer'].get('value')
                                        if ans_val is None:
                                            ans_val = cf['radio_answer'].get('name')
                                    # Treat string 'True' or name 'YES' as positive
                                    if str(ans_val).lower() in ('true', 'yes'):
                                        hard_negative_frames.append(int(frame_number))
                    
                    if bounding_boxes:
                        bounding_boxes.sort(key=lambda x: x['frame'])
                        row_dict['frames/bounding_box'] = json.dumps(bounding_boxes)
                    else:
                        row_dict['frames/bounding_box'] = None

                    if hard_negative_frames:
                        hard_negative_frames = sorted(set(hard_negative_frames))
                        row_dict['frames/hard_negative'] = json.dumps(hard_negative_frames)
                    else:
                        row_dict['frames/hard_negative'] = None
                    # --- End of Frame-level Extraction ---

                    classifications = annotations.get('classifications', [])
                    classification_answers_map = {}
                    for cf in classifications:
                        q_value = cf.get('value') # Question identifier
                        answer = None
                        if cf.get('radio_answer'):
                            answer = cf['radio_answer'].get('value')
                            if answer is None: # Fallback to name if value is not present
                                answer = cf['radio_answer'].get('name')
                        elif cf.get('checklist_answers'):
                            ans_list = []
                            for chk_ans in cf['checklist_answers']:
                                chk_val = chk_ans.get('value')
                                if chk_val is None: # Fallback to name
                                    chk_val = chk_ans.get('name')
                                if chk_val is not None:
                                    ans_list.append(str(chk_val))
                            if ans_list:
                                answer = "|".join(ans_list)
                        
                        if q_value and answer is not None:
                            classification_answers_map[q_value] = answer
                    
                    for class_val_name in TARGET_CLASSIFICATION_VALUES:
                        row_dict[f'projects/classifications/{class_val_name}'] = classification_answers_map.get(class_val_name)
                    classifications_found = True
        
        if not project_name_found:
            row_dict['projects/name'] = None
        if not classifications_found:
            for class_val_name in TARGET_CLASSIFICATION_VALUES:
                row_dict[f'projects/classifications/{class_val_name}'] = None
        
        all_rows_data.append(row_dict)

    df = pd.DataFrame(all_rows_data)
    return df


def extract_and_save_dataset(input_json_path, output_csv):
    """Helper function to call extract_dataset and save the result."""
    print(f"[INFO] Extracting data from {input_json_path}...")
    df = extract_dataset(input_json_path)
    if not df.empty:
        # Support either a CSV file path or an output directory
        output_path = output_csv
        is_csv_file = output_csv.lower().endswith('.csv')
        if not is_csv_file:
            # Treat as directory; ensure it exists and construct file name from input JSON
            os.makedirs(output_csv, exist_ok=True)
            output_path = os.path.join(
                output_csv,
                os.path.basename(input_json_path).replace('.json', '.csv')
            )
        else:
            # Ensure parent directory exists for the file path
            out_dir = os.path.dirname(output_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"[INFO] Successfully extracted {len(df)} records -> {output_path}")
    else:
        print("[INFO] No data extracted or DataFrame is empty.")


def main():
    parser = argparse.ArgumentParser(description="Import LabelBox annotation data to local machine or extract dataset to CSV.")
    subparsers = parser.add_subparsers(title='commands', dest='command', help='Available commands')
    subparsers.required = True # Make selecting a command mandatory

    # Create the parser for the "import" command
    parser_import = subparsers.add_parser('import-ds', help='Import data from LabelBox')
    parser_import.add_argument('--project-id', type=str, default="cmbhxm0p50pix07ybfyj2elqw", help='LabelBox export task ID (default: %(default)s)')
    parser_import.add_argument('--output-dir', type=str, required=True, help='Directory to save exported JSON data')
    parser_import.add_argument('--override', action='store_true', help='Force export even if JSON file exists')
    parser_import.set_defaults(func=import_dataset)

    # Create the parser for the "extract" command
    parser_extract = subparsers.add_parser('extract-ds', help='Extract dataset from JSON to CSV')
    parser_extract.add_argument('--input-json', type=str, required=True, help='Input dataset JSON file')
    parser_extract.add_argument('--output-csv', type=str, required=True, help='Output CSV file path (e.g., path/to/output.csv)')
    parser_extract.set_defaults(func=extract_and_save_dataset)

    args = parser.parse_args()

    if hasattr(args, 'func'):
        if args.command == 'import-ds':
            import_dataset(args)
        elif args.command == 'extract-ds':
            extract_and_save_dataset(args.input_json, args.output_csv)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
