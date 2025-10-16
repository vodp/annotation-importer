import argparse
import json
import csv
import os
from collections import OrderedDict

def extract_fields_from_row(row, project_id):
    # Fixed fields
    data_row = row.get('data_row', {})
    details = data_row.get('details', {})
    media = row.get('media_attributes', {})
    metadata_fields = row.get('metadata_fields', [])

    flat = OrderedDict()
    flat['data_row_id'] = data_row.get('id')
    flat['global_key'] = data_row.get('global_key')
    flat['row_data'] = data_row.get('row_data')
    flat['dataset_id'] = details.get('dataset_id')
    flat['dataset_name'] = details.get('dataset_name')
    flat['updated_at'] = details.get('updated_at')
    flat['frame_count'] = media.get('frame_count')

    # Metadata fields
    for field in metadata_fields:
        if 'schema_name' in field and 'value' in field:
            flat[field['schema_name']] = field['value']

    # Project/classification fields
    project = row.get('projects', {}).get(project_id, {})
    labels = project.get('labels', [])
    # We'll collect all classification answers as one field per classification value
    class_answers = {}
    for label in labels:
        classifications = label.get('annotations', {}).get('classifications', [])
        for c in classifications:
            cname = c.get('value')
            # radio_answer
            if 'radio_answer' in c and c['radio_answer']:
                answer = c['radio_answer'].get('value')
                class_answers[cname] = answer
            # checklist_answers
            elif 'checklist_answers' in c and c['checklist_answers']:
                answers = [ans.get('value') for ans in c['checklist_answers'] if 'value' in ans]
                class_answers[cname] = ' | '.join(answers)
    flat.update(class_answers)
    return flat

def main():
    parser = argparse.ArgumentParser(description="Extract fields from NDJSON and output as CSV.")
    parser.add_argument('--input', required=True, help='Input NDJSON file')
    parser.add_argument('--output', required=True, help='Output CSV file')
    parser.add_argument('--project-id', required=True, help='Project ID to extract from each row')
    args = parser.parse_args()

    print(f"[INFO] Reading NDJSON from {args.input}")
    with open(args.input, 'r') as fin:
        rows = [json.loads(line) for line in fin if line.strip()]
    print(f"[INFO] Loaded {len(rows)} rows.")

    # First pass: collect all possible columns
    columns = OrderedDict()
    extracted_rows = []
    for row in rows:
        flat = extract_fields_from_row(row, args.project_id)
        for k in flat.keys():
            columns[k] = None
        extracted_rows.append(flat)
    columns = list(columns.keys())

    print(f"[INFO] Writing CSV to {args.output} with columns: {columns}")
    with open(args.output, 'w', newline='') as fout:
        writer = csv.DictWriter(fout, fieldnames=columns)
        writer.writeheader()
        for flat in extracted_rows:
            writer.writerow(flat)
    print(f"[INFO] Extraction complete. {len(extracted_rows)} rows written.")

if __name__ == '__main__':
    main()
